package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.*;
import java.io.*;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;

/**
 * Node-local shared Kokoro runtime with adaptive V6.42.0 model residency.
 * The Engine decides requested vs effective retention from node memory pressure;
 * CACHED/PINNED owners may survive handle close, while TRANSIENT owners perform
 * full CPU/CUDA eviction when their last local handle closes.
 */
public final class KAISharedKokoroRuntime implements AutoCloseable {
    public static final String VERSION="V6.45.14";
    public record Info(String description,String ownerInstance,boolean proxy){}

    /**
     * V6.45.13 staged request retained between the CPU preparation worker and
     * the ordered render worker. The model-use lease stays open while prepared
     * tensors are queued so transient residency cannot be reclaimed mid-pipeline.
     */
    public static final class PreparedRequest implements AutoCloseable {
        private final KAISharedKokoroRuntime owner;
        private final KAIModelUse modelUse;
        private final List<KAIKokoroModel.PreparedSynthesis> parts;
        private final String text;
        private final Path voice;
        private final double speed;
        private final String language;
        private final int convThreadsPerChunk;
        private final long preparationMillis;
        private final boolean delegated;
        private final AtomicBoolean consumed=new AtomicBoolean(false);
        private final AtomicBoolean closed=new AtomicBoolean(false);

        private PreparedRequest(KAISharedKokoroRuntime owner,KAIModelUse modelUse,List<KAIKokoroModel.PreparedSynthesis> parts,
                String text,Path voice,double speed,String language,int convThreadsPerChunk,long preparationMillis,boolean delegated){
            this.owner=owner;this.modelUse=modelUse;this.parts=List.copyOf(parts==null?List.of():parts);
            this.text=text==null?"":text;this.voice=voice;this.speed=speed;this.language=language;
            this.convThreadsPerChunk=convThreadsPerChunk;this.preparationMillis=Math.max(0L,preparationMillis);this.delegated=delegated;
        }

        public int parts(){return parts.size();}
        public long preparationMillis(){return preparationMillis;}
        public boolean delegated(){return delegated;}
        public String language(){return language;}

        @Override public void close(){
            if(!closed.compareAndSet(false,true))return;
            if(modelUse!=null)try{modelUse.close();}catch(Exception ignored){}
        }
    }

    private static final ConcurrentHashMap<String,KAISharedKokoroRuntime> LOCAL_OWNERS=new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String,Object> LOAD_LOCKS=new ConcurrentHashMap<>();

    private final Path weights,config;
    private final KAIModelKey key;
    private final KAINodeRuntime runtime;
    private final AtomicBoolean handleClosed=new AtomicBoolean(false);
    private final AtomicInteger localHandleCount=new AtomicInteger();
    private KAISharedKokoroRuntime localOwner;
    private KAIModelLease lease;
    private KAIKokoroModel local;
    private KAILocalResourceServer server;
    private KAIModelRuntimeRegistry.Registration evictionRegistration;
    private volatile KAIModelResidency proxyOwner;
    private volatile KAINodeResourceSnapshot evictionBeforeSnapshot;
    private volatile KAIKokoroReleaseCertification.CleanupFacts lastCleanupFacts;
    private Info info;
    private Path voicePath;
    private KAIKokoroVoicePack voicePack;
    private final Object voiceLock=new Object();
    private final KAIKokoroChunkExecutionPolicy chunkExecutionPolicy=new KAIKokoroChunkExecutionPolicy();

    private KAISharedKokoroRuntime(Path weights,Path config)throws Exception{
        this.weights=weights.toAbsolutePath().normalize();
        this.config=config.toAbsolutePath().normalize();
        this.key=KAIModelKey.of("KOKORO",this.weights,Map.of("config",this.config.toString()));
        this.runtime=KAINodeRuntime.start();
        Object lock=LOAD_LOCKS.computeIfAbsent(key.id(),id->new Object());
        synchronized(lock){
            KAISharedKokoroRuntime existing=LOCAL_OWNERS.get(key.id());
            if(existing!=null&&existing.ownerReady()){
                this.localOwner=existing;
                existing.localHandleCount.incrementAndGet();
                this.info=new Info(existing.local.describe(),runtime.instanceId(),false);
                System.out.println("[KAI-KOKORO-RESIDENCY] stage=REUSE_LOCAL model="+key.id()+
                        " retention="+existing.lease.retentionMode()+" handles="+existing.localHandleCount.get());
                return;
            }

            KAIModelLease acquired=KAIModelResidencyManager.tryAcquire(key,runtime).orElse(null);
            KAIModelResidency observed=KAIModelResidencyManager.find(key).orElse(null);
            boolean owner=acquired!=null&&(observed==null||observed.ownedBy(runtime));
            if(owner){
                this.lease=acquired;
                KAIModelRetentionMode requestedRetention=lease.retentionMode();
                KAIResourceManager.HostExecutionAdmission hostAdmission=
                        KAIResourceManager.admitHostForExecution(key,key.size(),requestedRetention,true);
                if(hostAdmission.effectiveRetention()!=requestedRetention){
                    lease.configurePressureRetention(hostAdmission.effectiveRetention(),hostAdmission.reason());
                }
                KAIModelPlacementDecision d=KAIResourceManager.decidePlacement(key,0);
                lease.markPlacement(d);
                this.local=KAIKokoroModel.load(this.weights,this.config);
                reconcileActualHostFootprint(hostAdmission,this.local.hostResidentBytesEstimate());
                this.localOwner=this;
                this.localHandleCount.set(1);
                if (!KAIStandaloneTestScope.active()) this.server=KAILocalResourceServer.start(lease,this::handleLocal);
                lease.markState(d.gpu()?KAIModelResidencyState.GPU_RESIDENT:KAIModelResidencyState.CPU_RESIDENT);
                this.evictionRegistration=KAIModelRuntimeRegistry.register(lease,this::evictOwnedRuntime);
                LOCAL_OWNERS.put(key.id(),this);
                this.proxyOwner=null;
                this.info=new Info(local.describe(),runtime.instanceId(),false);
                System.out.println("[KAI-KOKORO-RESIDENCY] stage=READY model="+key.id()+
                        " retention="+lease.retentionMode()+" pinned="+lease.pinned()+
                        " priority="+lease.priority()+" placement="+d.placement()+
                        " hostResidentEstimateBytes="+local.hostResidentBytesEstimate());
            }else{
                if (KAIStandaloneTestScope.active())
                    throw new IllegalStateException("Standalone Task Builder requires local Kokoro ownership: " + key.id());
                this.localOwner=null;
                this.proxyOwner=awaitOwner();
                KAILocalResourceResponse r=invoke("kokoro.info",Map.of(),new byte[0]);
                if(!r.success())throw new IllegalStateException(r.error());
                this.info=new Info(r.metadata().getOrDefault("description",""),proxyOwner.ownerInstanceId(),true);
            }
        }
    }

    private void reconcileActualHostFootprint(KAIResourceManager.HostExecutionAdmission admission,long actualResidentBytes){
        if(lease==null||!lease.isOpen()||lease.retentionMode()==KAIModelRetentionMode.PINNED||
                lease.retentionMode()==KAIModelRetentionMode.TRANSIENT)return;
        KAIRamInfo baseline=admission==null?KAIRamInfo.query():admission.before();
        if(baseline==null||!baseline.available())return;
        long effectiveFree=admission==null?baseline.freeBytes():admission.effectiveFreeBytes();
        long required=KAIKokoroAdaptiveMemoryPolicy.cacheTargetBytes(baseline,actualResidentBytes);
        if(!KAIKokoroAdaptiveMemoryPolicy.cacheSafe(baseline,effectiveFree,actualResidentBytes)){
            lease.configurePressureRetention(KAIModelRetentionMode.TRANSIENT,"KOKORO_ACTUAL_HOST_FOOTPRINT");
            System.out.println("[KAI-KOKORO-RESIDENCY] stage=ACTUAL_FOOTPRINT_OVERRIDE model="+key.id()+
                    " effective=TRANSIENT actualResidentBytes="+Math.max(0L,actualResidentBytes)+
                    " effectiveFreeBytes="+effectiveFree+" cacheTargetBytes="+required);
        }
    }

    private boolean downgradeCachedAfterUseIfMemoryPressure(KAISharedKokoroRuntime owner){
        if(owner==null||owner.lease==null||!owner.lease.isOpen())return false;
        if(owner.lease.retentionMode()!=KAIModelRetentionMode.CACHED||!owner.lease.canEvict())return false;
        KAIRamInfo ram=KAIRamInfo.query();
        if(!ram.available())return false;
        if(!KAIKokoroAdaptiveMemoryPolicy.postUsePressure(ram))return false;
        long protectedFree=KAIKokoroAdaptiveMemoryPolicy.protectedFreeBytes(ram);
        owner.lease.configurePressureRetention(KAIModelRetentionMode.TRANSIENT,"POST_USE_LOW_RAM");
        System.out.println("[KAI-KOKORO-RESIDENCY] stage=POST_USE_PRESSURE_OVERRIDE model="+key.id()+
                " effective=TRANSIENT freeBytes="+ram.freeBytes()+
                " protectedFreeBytes="+protectedFree);
        return true;
    }

    public static KAISharedKokoroRuntime open(Path weights,Path config){
        try{return new KAISharedKokoroRuntime(weights,config);}
        catch(Exception e){throw e instanceof RuntimeException r?r:new IllegalStateException("Cannot open shared Kokoro runtime",e);}
    }
    public Info info(){return info;}
    public KAIKokoroModel localModel(){return localOwner==null?null:localOwner.local;}
    public boolean proxy(){return localOwner==null;}
    public java.util.Optional<KAIModelResidency> residency(){return KAIModelResidencyManager.find(key);}
    public KAIModelRetentionMode retentionMode(){
        KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);
        return r==null?KAIModelRetentionMode.CACHED:r.retentionMode();
    }
    public boolean evictIfIdle(){
        KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);
        if(r==null||!r.canEvict())return false;
        if(r.ownedBy(runtime))return KAIModelRuntimeRegistry.evictLocal(key.id());
        return r.hasLocalEndpoint()&&KAILocalResourceClient.requestEviction(r);
    }

    public KAIKokoroModel.Result synthesize(String text,Path voice,double speed)throws Exception{
        return synthesize(text,voice,speed,null);
    }

    /** CPU/I/O-only preparation for response TTS. No synthesis is executed and
     * the resident CUDA session remains lazy until the first real synthesis. */
    public PrewarmInfo prewarm(Path voice,String language)throws Exception{
        if(handleClosed.get())throw new IllegalStateException("Kokoro handle is closed: "+key.id());
        String resolvedLanguage=KAIKokoroPhonemizer.languageForRequest(voice,language);
        KAISharedKokoroRuntime owner=localOwner;
        if(owner!=null&&owner.ownerReady()){
            try(KAIModelUse use=owner.lease.beginTask()){return owner.prewarmLocal(voice,resolvedLanguage);}
        }
        if(owner!=null){
            try(KAISharedKokoroRuntime reopened=open(weights,config)){return reopened.prewarm(voice,resolvedLanguage);}
        }
        KAILocalResourceResponse r=invoke("kokoro.prewarm",Map.of(
                "voice",voice.toAbsolutePath().normalize().toString(),
                "language",resolvedLanguage),new byte[0]);
        if(!r.success())throw new IllegalStateException("Delegated Kokoro prewarm failed: "+r.error());
        return new PrewarmInfo(Boolean.parseBoolean(r.metadata().getOrDefault("voiceLoaded","true")),
                r.metadata().getOrDefault("language",resolvedLanguage),
                r.metadata().getOrDefault("cudaStatus","REMOTE_LAZY"),true);
    }

    public record PrewarmInfo(boolean voiceLoaded,String language,String cudaStatus,boolean proxy){}

    /** Explicit GPU residency/kernel warmup without generating or publishing audio. */
    public CudaWarmupInfo warmupCuda(int targetTokens,int generatorInputTime)throws Exception{
        if(handleClosed.get())throw new IllegalStateException("Kokoro handle is closed: "+key.id());
        KAISharedKokoroRuntime owner=localOwner;
        if(owner!=null&&owner.ownerReady()){
            try(KAIModelUse use=owner.lease.beginTask()){return owner.warmupCudaLocal(targetTokens,generatorInputTime);}
        }
        if(owner!=null){
            try(KAISharedKokoroRuntime reopened=open(weights,config)){return reopened.warmupCuda(targetTokens,generatorInputTime);}
        }
        KAILocalResourceResponse r=invoke("kokoro.cudaWarmup",Map.of(
                "targetTokens",Integer.toString(targetTokens),
                "generatorInputTime",Integer.toString(generatorInputTime)),new byte[0]);
        if(!r.success())throw new IllegalStateException("Delegated Kokoro CUDA warmup failed: "+r.error());
        return new CudaWarmupInfo(
                Boolean.parseBoolean(r.metadata().getOrDefault("ready","false")),
                Boolean.parseBoolean(r.metadata().getOrDefault("reused","false")),
                Integer.parseInt(r.metadata().getOrDefault("targetTokens","0")),
                Integer.parseInt(r.metadata().getOrDefault("generatorInputTime","0")),
                Long.parseLong(r.metadata().getOrDefault("wallMs","0")),
                Long.parseLong(r.metadata().getOrDefault("residentBytes","0")),
                Long.parseLong(r.metadata().getOrDefault("weightBytes","0")),
                Long.parseLong(r.metadata().getOrDefault("pooledBytes","0")),
                Integer.parseInt(r.metadata().getOrDefault("residentWeights","0")),
                Integer.parseInt(r.metadata().getOrDefault("pooledBuffers","0")),true);
    }

    public record CudaWarmupInfo(boolean ready,boolean reused,int targetTokens,int generatorInputTime,
                                 long wallMs,long residentBytes,long weightBytes,long pooledBytes,
                                 int residentWeights,int pooledBuffers,boolean proxy){}

    private synchronized CudaWarmupInfo warmupCudaLocal(int targetTokens,int generatorInputTime){
        KAIKokoroModel.CudaWarmupInfo w=local.warmupCuda(targetTokens,generatorInputTime);
        KAIKokoroLog.out("[KAI-KOKORO-PREWARM]",
                "stage=GPU_READY ready="+w.ready()+" reused="+w.reused()+
                " targetTokens="+w.targetTokens()+" generatorInputTime="+w.generatorInputTime()+
                " wallMs="+w.wallMs()+" residentMiB="+String.format(java.util.Locale.ROOT,"%.1f",w.residentBytes()/1048576.0)+
                " weightMiB="+String.format(java.util.Locale.ROOT,"%.1f",w.weightBytes()/1048576.0)+
                " poolMiB="+String.format(java.util.Locale.ROOT,"%.1f",w.pooledBytes()/1048576.0)+
                " weights="+w.residentWeights()+" poolBuffers="+w.pooledBuffers()+
                " audioGenerated=false");
        return new CudaWarmupInfo(w.ready(),w.reused(),w.targetTokens(),w.generatorInputTime(),
                w.wallMs(),w.residentBytes(),w.weightBytes(),w.pooledBytes(),
                w.residentWeights(),w.pooledBuffers(),false);
    }

    private synchronized PrewarmInfo prewarmLocal(Path voice,String language)throws Exception{
        Path normalizedVoice=voice.toAbsolutePath().normalize();
        if(voicePack==null||voicePath==null||!voicePath.equals(normalizedVoice)){
            voicePack=KAIKokoroVoicePack.load(normalizedVoice);
            voicePath=normalizedVoice;
        }
        String warmedLanguage=KAIKokoroGruutPhonemizer.prewarmLanguage(language);
        String cudaStatus=local.residentCudaStatus();
        KAIKokoroLog.out("[KAI-KOKORO-PREWARM]",
                "stage=READY language="+warmedLanguage+" voice="+normalizedVoice+
                " voiceLoaded=true cudaStatus="+cudaStatus+
                " gpuActivation="+(cudaStatus.startsWith("PENDING_LAZY_INIT")?"DEFERRED_UNTIL_SYNTHESIS":"ALREADY_READY"));
        return new PrewarmInfo(true,warmedLanguage,cudaStatus,false);
    }

    /**
     * Semantic-language synthesis. The explicit language is authoritative for G2P
     * and is independent of the physical ResourceGrid blob name of the voice file.
     */
    public KAIKokoroModel.Result synthesize(String text,Path voice,double speed,String language)throws Exception{
        if(handleClosed.get())throw new IllegalStateException("Kokoro handle is closed: "+key.id());
        String resolvedLanguage=KAIKokoroPhonemizer.languageForRequest(voice,language);
        KAISharedKokoroRuntime owner=localOwner;
        if(owner!=null&&owner.ownerReady()){
            try(KAIModelUse use=owner.lease.beginTask()){return owner.synthesizeLocal(text,voice,speed,resolvedLanguage);}
        }
        if(owner!=null){
            // The cached owner may have been evicted under RAM/VRAM pressure after this
            // handle was opened. Reacquire transparently instead of retaining stale weights.
            try(KAISharedKokoroRuntime reopened=open(weights,config)){return reopened.synthesize(text,voice,speed,resolvedLanguage);}
        }
        KAILocalResourceResponse r=invoke("kokoro.synthesize",Map.of("text",text==null?"":text,
                "voice",voice.toAbsolutePath().normalize().toString(),"speed",Double.toString(speed),
                "language",resolvedLanguage),new byte[0]);
        if(!r.success())throw new IllegalStateException("Delegated Kokoro failed: "+r.error());
        return decode(r.payload());
    }

    /**
     * V6.45.13 pipeline preparation entry point. Local resident runtimes split
     * G2P/ALBERT/CPU-midpipe from the ordered generator render. Delegated owners
     * preserve correctness by deferring to the legacy atomic synthesis path.
     */
    public PreparedRequest prepareSynthesis(String text,Path voice,double speed,String language)throws Exception{
        return prepareSynthesis(text,voice,speed,language,1);
    }

    /**
     * V6.45.13 multi-inflight preparation entry point. The explicit concurrent
     * preparation count is used only to divide the shared host convolution
     * budget fairly; the resident CUDA graph itself remains serialized.
     */
    public PreparedRequest prepareSynthesis(String text,Path voice,double speed,String language,int concurrentPreparations)throws Exception{
        if(handleClosed.get())throw new IllegalStateException("Kokoro handle is closed: "+key.id());
        String resolvedLanguage=KAIKokoroPhonemizer.languageForRequest(voice,language);
        int prepParallelism=Math.max(1,Math.min(8,concurrentPreparations));
        KAISharedKokoroRuntime owner=localOwner;
        if(owner!=null&&owner.ownerReady()){
            KAIModelUse use=owner.lease.beginTask();
            try{return owner.prepareSynthesisLocal(text,voice,speed,resolvedLanguage,use,prepParallelism);}
            catch(Exception failure){try{use.close();}catch(Exception ignored){}throw failure;}
        }
        // A stale local owner or remote proxy cannot safely carry prepared model
        // tensors across processes. Preserve behavior and defer atomic synthesis.
        return new PreparedRequest(this,null,List.of(),text,voice.toAbsolutePath().normalize(),speed,resolvedLanguage,1,0L,true);
    }

    public KAIKokoroModel.Result synthesizePrepared(PreparedRequest prepared)throws Exception{
        if(prepared==null)throw new IllegalArgumentException("Prepared Kokoro request is null");
        if(!prepared.consumed.compareAndSet(false,true))throw new IllegalStateException("Prepared Kokoro request already consumed");
        try{
            if(prepared.delegated){
                return synthesize(prepared.text,prepared.voice,prepared.speed,prepared.language);
            }
            KAISharedKokoroRuntime target=prepared.owner;
            if(target==null||!target.ownerReady())throw new IllegalStateException("Prepared Kokoro owner is no longer ready");
            long renderStarted=System.nanoTime();
            ArrayList<KAIKokoroModel.Result> results=new ArrayList<>(prepared.parts.size());
            int index=0;
            for(KAIKokoroModel.PreparedSynthesis part:prepared.parts){
                int partIndex=++index;
                long partStarted=System.nanoTime();
                KAIKokoroModel.Result result=KAIKokoroMath.withConvThreadBudget(prepared.convThreadsPerChunk,()->target.local.synthesizePrepared(part));
                results.add(result);
                KAIKokoroLog.out("[KAI-KOKORO-PIPELINE]","stage=PART_RENDERED index="+partIndex+"/"+prepared.parts.size()+
                        " tokens="+result.tokenIds().length+" samples="+result.audio().length+
                        " renderWallMs="+TimeUnit.NANOSECONDS.toMillis(System.nanoTime()-partStarted)+
                        " prepareMs="+part.prepareMillis()+" thread="+Thread.currentThread().getName());
            }
            long renderWallMs=TimeUnit.NANOSECONDS.toMillis(System.nanoTime()-renderStarted);
            KAIKokoroModel.Result merged=mergePreparedResults(results,prepared.preparationMillis+renderWallMs);
            KAIKokoroLog.out("[KAI-KOKORO-PIPELINE]","stage=REQUEST_RENDERED parts="+results.size()+
                    " prepareMs="+prepared.preparationMillis+" renderWallMs="+renderWallMs+
                    " samples="+merged.audio().length+" joinOrder=ORIGINAL_INDEX");
            return merged;
        }finally{prepared.close();}
    }

    private PreparedRequest prepareSynthesisLocal(String text,Path voice,double speed,String language,KAIModelUse use,int prepParallelism)throws Exception{
        Path normalizedVoice=voice.toAbsolutePath().normalize();
        KAIKokoroVoicePack activeVoicePack;
        synchronized(voiceLock){
            if(voicePack==null||voicePath==null||!voicePath.equals(normalizedVoice)){
                voicePack=KAIKokoroVoicePack.load(normalizedVoice);voicePath=normalizedVoice;
            }
            activeVoicePack=voicePack;
        }
        String original=text==null?"":text.trim();
        boolean explicitIpa=original.regionMatches(true,0,"ipa:",0,4);
        String chunkSource=explicitIpa?original.substring(4).trim():original;
        int modelContext=local.config().contextLength;
        int requested=Integer.getInteger("kai.kokoro.chunk.max.tokens",450);
        int safeMax=Math.max(16,Math.min(requested,Math.max(16,modelContext-8)));
        int maxChunks=Math.max(1,Integer.getInteger("kai.kokoro.chunk.max.parts",64));
        List<String> chunks=KAIKokoroTextChunker.split(chunkSource,safeMax,maxChunks,candidate->{
            String requestText=explicitIpa?"ipa:"+candidate:candidate;
            try{return kokoroTokenCount(KAIKokoroPhonemizer.phonemizeQuiet(requestText,normalizedVoice,language));}
            catch(IOException ex){
                if(!KAIKokoroPhonemizer.isEmptyPhonemesFailure(ex))throw ex;
                return KAIKokoroTextChunker.planningFallbackTokenCount(candidate);
            }
        });
        KAIKokoroChunkExecutionPolicy.Decision execution=chunkExecutionPolicy.decide(
                chunks.size(),false,Runtime.getRuntime().availableProcessors(),KAIKokoroMath.maxConvThreads(),
                local.residentCudaRequested()||KAIKokoroMath.cudaRequested());
        int convThreadsPerChunk=Math.min(execution.convThreadsPerChunk(),
                pipelineConvThreadBudget(Runtime.getRuntime().availableProcessors(),KAIKokoroMath.maxConvThreads(),prepParallelism));
        long started=System.nanoTime();
        ArrayList<KAIKokoroModel.PreparedSynthesis> preparedParts=new ArrayList<>(chunks.size());
        int index=0;
        for(String chunk:chunks){
            String requestText=explicitIpa?"ipa:"+chunk:chunk;
            String phonemes=KAIKokoroPhonemizer.phonemize(requestText,normalizedVoice,language);
            float[] style=activeVoicePack.styleForPhonemes(phonemes);
            int partIndex=++index;
            long partStarted=System.nanoTime();
            KAIKokoroModel.PreparedSynthesis part=KAIKokoroMath.withConvThreadBudget(convThreadsPerChunk,
                    ()->local.preparePhonemes(phonemes,style,speed));
            preparedParts.add(part);
            KAIKokoroLog.out("[KAI-KOKORO-PIPELINE]","stage=PART_PREPARED index="+partIndex+"/"+chunks.size()+
                    " tokens="+part.tokenCount()+" prepWallMs="+TimeUnit.NANOSECONDS.toMillis(System.nanoTime()-partStarted)+
                    " residentGenerator="+part.residentGenerator()+" thread="+Thread.currentThread().getName());
        }
        long prepareMs=TimeUnit.NANOSECONDS.toMillis(System.nanoTime()-started);
        KAIKokoroLog.out("[KAI-KOKORO-PIPELINE]","stage=REQUEST_PREPARED parts="+preparedParts.size()+
                " prepareMs="+prepareMs+" prepParallelism="+prepParallelism+
                " convThreadsPerChunk="+convThreadsPerChunk+
                " cudaLane=SERIALIZED_PER_ENGINE policy=BOUNDED_MULTI_INFLIGHT_V6.45.13");
        return new PreparedRequest(this,use,preparedParts,original,normalizedVoice,speed,language,convThreadsPerChunk,prepareMs,false);
    }


    static int pipelineConvThreadBudget(int availableProcessors,int convThreadsMax,int prepParallelism){
        int cpus=Math.max(1,availableProcessors);
        int convMax=Math.max(1,convThreadsMax);
        int preps=Math.max(1,Math.min(8,prepParallelism));
        // Two preparation workers on a 16-core host therefore receive at most
        // eight convolution workers each. Render remains a single ordered lane
        // and alternates GPU work with CPU post-processing instead of reserving
        // another full preparation share.
        return Math.max(1,Math.min(convMax,cpus/preps));
    }

    private static KAIKokoroModel.Result mergePreparedResults(List<KAIKokoroModel.Result> parts,long wallMs){
        if(parts.isEmpty())return new KAIKokoroModel.Result(new float[0],new int[0],"",new int[0],Math.max(0L,wallMs));
        if(parts.size()==1){
            KAIKokoroModel.Result r=parts.get(0);
            return new KAIKokoroModel.Result(r.audio(),r.durations(),r.phonemes(),r.tokenIds(),Math.max(r.millis(),wallMs));
        }
        int totalSamples=0,totalDurations=0,totalTokenIds=0;StringBuilder ph=new StringBuilder();
        for(KAIKokoroModel.Result r:parts){
            totalSamples=Math.addExact(totalSamples,r.audio().length);totalDurations=Math.addExact(totalDurations,r.durations().length);
            totalTokenIds=Math.addExact(totalTokenIds,r.tokenIds().length);if(ph.length()>0)ph.append(' ');if(r.phonemes()!=null)ph.append(r.phonemes());
        }
        float[] audio=new float[totalSamples];int[] durations=new int[totalDurations];int[] ids=new int[totalTokenIds];
        int ao=0,doo=0,to=0;for(KAIKokoroModel.Result r:parts){
            System.arraycopy(r.audio(),0,audio,ao,r.audio().length);ao+=r.audio().length;
            System.arraycopy(r.durations(),0,durations,doo,r.durations().length);doo+=r.durations().length;
            System.arraycopy(r.tokenIds(),0,ids,to,r.tokenIds().length);to+=r.tokenIds().length;
        }
        return new KAIKokoroModel.Result(audio,durations,ph.toString(),ids,Math.max(0L,wallMs));
    }

    private boolean ownerReady(){
        return lease!=null&&lease.isOpen()&&local!=null&&
                (lease.state()==KAIModelResidencyState.CPU_RESIDENT||lease.state()==KAIModelResidencyState.GPU_RESIDENT);
    }

    /**
     * Long-text aware synthesis. The model/config/voice remain resident for the
     * complete request; only the text is segmented when its real Kokoro token
     * count would exceed the configured safe target.
     */
    private synchronized KAIKokoroModel.Result synthesizeLocal(String text,Path voice,double speed,String language)throws Exception{
        Path normalizedVoice=voice.toAbsolutePath().normalize();
        if(voicePack==null||voicePath==null||!voicePath.equals(normalizedVoice)){voicePack=KAIKokoroVoicePack.load(normalizedVoice);voicePath=normalizedVoice;}

        String original=text==null?"":text.trim();
        boolean explicitIpa=original.regionMatches(true,0,"ipa:",0,4);
        String chunkSource=explicitIpa?original.substring(4).trim():original;
        int modelContext=local.config().contextLength;
        int requested=Integer.getInteger("kai.kokoro.chunk.max.tokens",450);
        int safeMax=Math.max(16,Math.min(requested,Math.max(16,modelContext-8)));
        int maxChunks=Math.max(1,Integer.getInteger("kai.kokoro.chunk.max.parts",64));

        java.util.List<String> chunks=KAIKokoroTextChunker.split(chunkSource,safeMax,maxChunks,candidate->{
            String requestText=explicitIpa?"ipa:"+candidate:candidate;
            try{
                String ph=KAIKokoroPhonemizer.phonemizeQuiet(requestText,normalizedVoice,language);
                return kokoroTokenCount(ph);
            }catch(IOException ex){
                if(!KAIKokoroPhonemizer.isEmptyPhonemesFailure(ex))throw ex;
                int fallback=KAIKokoroTextChunker.planningFallbackTokenCount(candidate);
                KAIKokoroLog.out("[KAI-KOKORO-CHUNK]","stage=PLANNING_G2P_EMPTY chars="+
                        candidate.codePointCount(0,candidate.length())+" fallbackTokens="+fallback+
                        " pronounceable="+(fallback>0)+" action="+(fallback>0?"HEURISTIC_COUNT":"ZERO_TOKENS"));
                return fallback;
            }
        });
        boolean residentCuda=local.residentCudaRequested();
        boolean parallelDefault=!residentCuda;
        boolean parallelEnabled=Boolean.parseBoolean(System.getProperty("kai.kokoro.chunk.parallel",Boolean.toString(parallelDefault)));
        if(residentCuda && !Boolean.parseBoolean(System.getProperty("kai.kokoro.cuda.resident.chunk.parallel","false"))) parallelEnabled=false;
        KAIKokoroChunkExecutionPolicy.Decision execution=chunkExecutionPolicy.decide(
                chunks.size(),parallelEnabled,Runtime.getRuntime().availableProcessors(),
                KAIKokoroMath.maxConvThreads(),residentCuda || KAIKokoroMath.cudaRequested());
        int parallelism=execution.parallelism();
        int convThreadsPerChunk=execution.convThreadsPerChunk();
        KAIKokoroLog.out("[KAI-KOKORO-CHUNK]","stage=PLAN sourceChars="+original.codePointCount(0,original.length())+
                " chunks="+chunks.size()+" targetTokens="+safeMax+" modelContext="+modelContext+" maxChunks="+maxChunks+
                " explicitIpa="+explicitIpa+" parallel="+execution.parallel()+" parallelism="+parallelism+
                " adaptive="+execution.adaptive()+" policyReason="+execution.reason()+
                " cpu.available="+execution.availableProcessors()+" convThreadsMax="+execution.convThreadsMax()+
                " convThreadsPerChunk="+convThreadsPerChunk+" cudaRequested="+execution.cudaRequested()+
                " residentCuda="+residentCuda+" residentCudaStatus="+local.residentCudaStatus()+
                " cudaLane=SERIALIZED_PER_ENGINE");

        if(chunks.size()==1){
            String requestText=explicitIpa?"ipa:"+chunks.get(0):chunks.get(0);
            return synthesizeChunkLocal(requestText,normalizedVoice,voicePack,speed,language,1,1,convThreadsPerChunk);
        }

        long requestStarted=System.nanoTime();
        final KAIKokoroVoicePack activeVoicePack=voicePack;
        java.util.List<KAIKokoroModel.Result> parts=KAIKokoroParallelChunkExecutor.execute(
                chunks,parallelism,(chunk,index,count)->{
                    String requestText=explicitIpa?"ipa:"+chunk:chunk;
                    return synthesizeChunkLocal(requestText,normalizedVoice,activeVoicePack,speed,language,index,count,convThreadsPerChunk);
                });
        long wallMs=TimeUnit.NANOSECONDS.toMillis(System.nanoTime()-requestStarted);
        long sumPartMs=0;int totalSamples=0,totalDurations=0,totalTokenIds=0;
        StringBuilder allPhonemes=new StringBuilder();
        for(KAIKokoroModel.Result part:parts){
            sumPartMs+=part.millis();
            totalSamples=Math.addExact(totalSamples,part.audio().length);
            totalDurations=Math.addExact(totalDurations,part.durations().length);
            totalTokenIds=Math.addExact(totalTokenIds,part.tokenIds().length);
            if(allPhonemes.length()>0)allPhonemes.append(' ');
            if(part.phonemes()!=null)allPhonemes.append(part.phonemes());
        }
        float[] audio=new float[totalSamples];int[] durations=new int[totalDurations];int[] tokenIds=new int[totalTokenIds];
        int ao=0,doo=0,to=0;
        for(KAIKokoroModel.Result part:parts){
            System.arraycopy(part.audio(),0,audio,ao,part.audio().length);ao+=part.audio().length;
            System.arraycopy(part.durations(),0,durations,doo,part.durations().length);doo+=part.durations().length;
            System.arraycopy(part.tokenIds(),0,tokenIds,to,part.tokenIds().length);to+=part.tokenIds().length;
        }
        KAIKokoroChunkExecutionPolicy.Observation observation=chunkExecutionPolicy.observe(execution,wallMs,sumPartMs);
        KAIKokoroLog.out("[KAI-KOKORO-CHUNK]","stage=MERGED chunks="+parts.size()+" samples="+audio.length+
                " seconds="+String.format(java.util.Locale.ROOT,"%.3f",audio.length/(double)KAIKokoroModel.SAMPLE_RATE)+
                " wallMs="+wallMs+" sumPartMs="+sumPartMs+" parallelism="+parallelism+
                " convThreadsPerChunk="+convThreadsPerChunk+" overlapFactor="+observation.factor()+
                " estimatedOverlapMs="+observation.estimatedOverlapMs()+" poorOverlap="+observation.poorOverlap()+
                " poorStreak="+observation.poorOverlapStreak()+" cooldownRemaining="+observation.cooldownRemaining()+
                " joinOrder=ORIGINAL_INDEX");
        return new KAIKokoroModel.Result(audio,durations,allPhonemes.toString(),tokenIds,wallMs);
    }

    private KAIKokoroModel.Result synthesizeChunkLocal(String text,Path voice,KAIKokoroVoicePack activeVoicePack,double speed,String language,int index,int count,int convThreadsPerChunk)throws Exception{
        String phonemes=KAIKokoroPhonemizer.phonemize(text,voice,language);
        int tokens=kokoroTokenCount(phonemes);
        KAIKokoroLog.out("[KAI-KOKORO-CHUNK]","stage=BEGIN index="+index+"/"+count+" tokens="+tokens+
                " phonemeChars="+phonemes.codePointCount(0,phonemes.length())+" convThreadsBudget="+convThreadsPerChunk+
                " thread="+Thread.currentThread().getName());
        float[] style=activeVoicePack.styleForPhonemes(phonemes);
        KAIKokoroModel.Result result=KAIKokoroMath.withConvThreadBudget(convThreadsPerChunk,
                ()->local.synthesizePhonemes(phonemes,style,speed));
        KAIKokoroLog.out("[KAI-KOKORO-CHUNK]","stage=COMPLETE index="+index+"/"+count+" tokens="+result.tokenIds().length+
                " samples="+result.audio().length+" ms="+result.millis()+" convThreadsBudget="+convThreadsPerChunk+
                " thread="+Thread.currentThread().getName());
        return result;
    }

    private int kokoroTokenCount(String phonemes){
        int n=2; // BOS/EOS added by KAIKokoroConfig.encodePhonemes
        if(phonemes!=null){
            int[] cps=phonemes.codePoints().toArray();
            for(int cp:cps)if(local.config().vocab.containsKey(new String(Character.toChars(cp))))n++;
        }
        return n;
    }
    private KAILocalResourceResponse handleLocal(KAILocalResourceRequest req)throws Exception{long t0=System.nanoTime();if("kokoro.info".equals(req.operation()))return KAILocalResourceResponse.ok(req,Map.of("description",local.describe()),new byte[0],lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);if("kokoro.prewarm".equals(req.operation())){PrewarmInfo w=prewarmLocal(Path.of(req.meta("voice","")),req.meta("language",""));return KAILocalResourceResponse.ok(req,Map.of("voiceLoaded",Boolean.toString(w.voiceLoaded()),"language",w.language(),"cudaStatus",w.cudaStatus()),new byte[0],lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);}if("kokoro.cudaWarmup".equals(req.operation())){CudaWarmupInfo w=warmupCudaLocal(Integer.parseInt(req.meta("targetTokens","450")),Integer.parseInt(req.meta("generatorInputTime","1800")));return KAILocalResourceResponse.ok(req,Map.of("ready",Boolean.toString(w.ready()),"reused",Boolean.toString(w.reused()),"targetTokens",Integer.toString(w.targetTokens()),"generatorInputTime",Integer.toString(w.generatorInputTime()),"wallMs",Long.toString(w.wallMs()),"residentBytes",Long.toString(w.residentBytes()),"weightBytes",Long.toString(w.weightBytes()),"pooledBytes",Long.toString(w.pooledBytes()),"residentWeights",Integer.toString(w.residentWeights()),"pooledBuffers",Integer.toString(w.pooledBuffers())),new byte[0],lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);}if("kokoro.synthesize".equals(req.operation())){KAIKokoroModel.Result r=synthesizeLocal(req.meta("text",""),Path.of(req.meta("voice","")),Double.parseDouble(req.meta("speed","1.0")),req.meta("language",""));return KAILocalResourceResponse.ok(req,Map.of(),encode(r),lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);}return KAILocalResourceResponse.error(req,"UNSUPPORTED_OPERATION",lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);}
    private KAILocalResourceResponse invoke(String op,Map<String,String> meta,byte[] payload){proxyOwner=KAIModelResidencyManager.find(key).orElse(proxyOwner);return KAILocalResourceClient.invoke(proxyOwner,KAILocalResourceRequest.of(key.id(),op,meta,payload));}
    private KAIModelResidency awaitOwner()throws InterruptedException{long deadline=System.nanoTime()+Math.max(5000L,Long.getLong("kai.resource.owner.wait.ms",180000L))*1_000_000L;do{KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);if(r!=null&&(r.state()==KAIModelResidencyState.CPU_RESIDENT||r.state()==KAIModelResidencyState.GPU_RESIDENT)&&r.hasLocalEndpoint()&&"KAI_LOCAL_IPC_V2".equals(r.localEndpointProtocol()))return r;Thread.sleep(100);}while(System.nanoTime()<deadline);throw new IllegalStateException("Kokoro owner did not become ready: "+key.id());}
    private static byte[] encode(KAIKokoroModel.Result r){try{ByteArrayOutputStream b=new ByteArrayOutputStream();DataOutputStream o=new DataOutputStream(b);float[] a=r.audio();o.writeInt(a.length);for(float f:a)o.writeFloat(f);int[] d=r.durations();o.writeInt(d.length);for(int x:d)o.writeInt(x);o.writeUTF(r.phonemes()==null?"":r.phonemes());int[] ids=r.tokenIds();o.writeInt(ids.length);for(int x:ids)o.writeInt(x);o.writeLong(r.millis());o.flush();return b.toByteArray();}catch(IOException e){throw new IllegalStateException(e);}}
    private static KAIKokoroModel.Result decode(byte[] p){try{DataInputStream in=new DataInputStream(new ByteArrayInputStream(p));int n=in.readInt();float[] a=new float[n];for(int i=0;i<n;i++)a[i]=in.readFloat();int nd=in.readInt();int[] d=new int[nd];for(int i=0;i<nd;i++)d[i]=in.readInt();String ph=in.readUTF();int ni=in.readInt();int[] ids=new int[ni];for(int i=0;i<ni;i++)ids[i]=in.readInt();return new KAIKokoroModel.Result(a,d,ph,ids,in.readLong());}catch(IOException e){throw new IllegalStateException(e);}}

    private void evictOwnedRuntime(){
        evictionBeforeSnapshot=KAINodeResourceSnapshot.capture(0);
        long hostEstimate=local==null?0L:local.hostResidentBytesEstimate();
        System.out.println("[KAI-KOKORO-RESIDENCY] stage=FULL_EVICTION_BEGIN model="+key.id()+
                " hostResidentEstimateBytes="+hostEstimate+" "+evictionBeforeSnapshot.compact());
        LOCAL_OWNERS.remove(key.id(),this);
        if(server!=null)try{server.close();}catch(Exception ignored){}
        server=null;
        KAIKokoroModel m=local;local=null;
        KAIKokoroModel.CleanupSnapshot cleanup=null;
        if(m!=null)try{
            m.close();
            cleanup=m.cleanupSnapshot();
        }catch(Exception e){
            System.err.println("[KAI-KOKORO-RESIDENCY] stage=MODEL_CLOSE_WARNING model="+key.id()+" error="+e);
        }
        voicePack=null;voicePath=null;
        lastCleanupFacts=cleanup==null?null:new KAIKokoroReleaseCertification.CleanupFacts(
                cleanup.modelClosed(),cleanup.cudaSessionClosed(),cleanup.legacyCudaStateReleased(),
                cleanup.hostReferencesReleased(),voicePack==null&&voicePath==null,server==null,
                cleanup.weightNormCacheBytesAfter(),cleanup.cudaResidentBytesAfter());
        System.out.println("[KAI-KOKORO-RESIDENCY] stage=FULL_EVICTION_COMPLETE model="+key.id()+
                " cpuModelReleased=true cudaSessionClosed="+(lastCleanupFacts!=null&&lastCleanupFacts.cudaSessionClosed())+
                " legacyCudaStateReleased="+(lastCleanupFacts!=null&&lastCleanupFacts.legacyCudaStateReleased())+
                " weightNormCacheCleared="+(lastCleanupFacts!=null&&lastCleanupFacts.weightNormCacheBytesAfter()==0L)+
                " hostReferencesReleased="+(lastCleanupFacts!=null&&lastCleanupFacts.hostReferencesReleased())+
                " voiceReferencesReleased="+(lastCleanupFacts!=null&&lastCleanupFacts.voiceReferencesReleased())+
                " localServerReleased="+(lastCleanupFacts!=null&&lastCleanupFacts.localServerReleased()));
    }

    @Override public void close(){
        if(!handleClosed.compareAndSet(false,true))return;
        KAISharedKokoroRuntime owner=localOwner;
        if(owner==null)return;
        int handles=Math.max(0,owner.localHandleCount.decrementAndGet());
        if(owner.localHandleCount.get()<0)owner.localHandleCount.set(0);
        KAIModelRetentionMode mode=owner.lease==null?KAIModelRetentionMode.CACHED:owner.lease.retentionMode();
        if(handles==0&&mode==KAIModelRetentionMode.CACHED){
            downgradeCachedAfterUseIfMemoryPressure(owner);
            mode=owner.lease==null?mode:owner.lease.retentionMode();
        }
        boolean evicted=false;
        if(handles==0&&mode==KAIModelRetentionMode.TRANSIENT&&owner.lease!=null&&owner.lease.canEvict())
            evicted=KAIModelRuntimeRegistry.evictLocal(key.id());
        if(evicted)KAIKokoroReleaseCertification.certify(key,owner.evictionBeforeSnapshot,owner.lastCleanupFacts);
        System.out.println("[KAI-KOKORO-RESIDENCY] stage=HANDLE_CLOSE model="+key.id()+
                " retention="+mode+" handles="+handles+" transientEvicted="+evicted);
    }
}
