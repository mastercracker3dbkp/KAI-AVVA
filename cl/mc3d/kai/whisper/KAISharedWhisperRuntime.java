package cl.mc3d.kai.whisper;

import cl.mc3d.kai.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.*;
import java.util.function.Consumer;

/**
 * Node-local shared Whisper runtime with generic v6.39.0 model residency.
 * CACHED/PINNED owners survive handle close; TRANSIENT owners unload when the
 * last local handle closes. Model type does not affect eviction priority.
 */
public final class KAISharedWhisperRuntime implements AutoCloseable {
    public static final String VERSION="V6.42.3";
    public record Info(String family,int nMels,String summary,String ownerInstance,boolean proxy){}

    private static final ConcurrentHashMap<String,KAISharedWhisperRuntime> LOCAL_OWNERS=new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String,Object> LOAD_LOCKS=new ConcurrentHashMap<>();

    private final Path path;
    private final KAIModelKey key;
    private final KAINodeRuntime runtime;
    private final AtomicBoolean handleClosed=new AtomicBoolean(false);
    private final AtomicInteger localHandleCount=new AtomicInteger();
    private KAISharedWhisperRuntime localOwner;
    private KAIModelLease lease;
    private KAIWhisperModel local;
    private KAILocalResourceServer server;
    private KAIModelRuntimeRegistry.Registration evictionRegistration;
    private volatile KAIModelResidency proxyOwner;
    private Info info;

    private KAISharedWhisperRuntime(Path path) throws Exception {
        this.path=path.toAbsolutePath().normalize();
        this.key=KAIModelKey.of("WHISPER_GGML",this.path);
        this.runtime=KAINodeRuntime.start();
        Object lock=LOAD_LOCKS.computeIfAbsent(key.id(),id->new Object());
        synchronized(lock){
            KAISharedWhisperRuntime existing=LOCAL_OWNERS.get(key.id());
            if(existing!=null&&existing.ownerReady()){
                this.localOwner=existing;
                existing.localHandleCount.incrementAndGet();
                this.info=new Info(existing.local.hparams.family(),existing.local.hparams.nMels,
                        existing.local.summary(),runtime.instanceId(),false);
                System.out.println("[KAI-WHISPER-RESIDENCY] stage=REUSE_LOCAL model="+key.id()
                        +" retention="+existing.lease.retentionMode()+" handles="+existing.localHandleCount.get());
                return;
            }

            KAIModelLease acquired=KAIModelResidencyManager.tryAcquire(key,runtime).orElse(null);
            KAIModelResidency observed=KAIModelResidencyManager.find(key).orElse(null);
            boolean owner=acquired!=null&&(observed==null||observed.ownedBy(runtime));
            if(owner){
                this.lease=acquired;
                try{
                    KAIModelRetentionMode requestedRetention=lease.retentionMode();
                    KAIModelPlacementDecision d=KAIResourceManager.decidePlacement(key,0);
                    long gpuHostWorkingSet=d.gpu()?gpuHostWorkingSetBytes(key.size()):0L;
                    KAIResourceManager.HostExecutionAdmission hostAdmission=
                            KAIResourceManager.admitHostForExecution(
                                    key,key.size(),requestedRetention,
                                    lease.evictable()&&!lease.pinned(),
                                    gpuHostWorkingSet,
                                    d.gpu()?"WHISPER_GPU_PRIMARY":"WHISPER_CPU");
                    if(hostAdmission.effectiveRetention()!=requestedRetention){
                        lease.configurePressureRetention(hostAdmission.effectiveRetention(),hostAdmission.reason());
                    }
                    System.out.println("[KAI-WHISPER-MEMORY-POLICY] model="+key.id()
                            +" requestedRetention="+hostAdmission.requestedRetention()
                            +" effectiveRetention="+hostAdmission.effectiveRetention()
                            +" fullPageInAllowed="+hostAdmission.fullPageInAllowed()
                            +" cacheTargetBytes="+hostAdmission.cacheTargetBytes()
                            +" executionFloorBytes="+hostAdmission.executionFloorBytes()
                            +" gpuHostWorkingSetBytes="+gpuHostWorkingSet
                            +" placement="+d.placement()
                            +" effectiveFreeBytes="+hostAdmission.effectiveFreeBytes()
                            +" reason="+hostAdmission.reason());
                    lease.markPlacement(d);
                    this.local=KAIWhisperGGMLLoader.load(this.path);
                    this.localOwner=this;
                    this.localHandleCount.set(1);
                    if (!KAIStandaloneTestScope.active()) this.server=KAILocalResourceServer.start(lease,this::handleLocal);
                    lease.markState(d.gpu()?KAIModelResidencyState.GPU_RESIDENT:KAIModelResidencyState.CPU_RESIDENT);
                    this.evictionRegistration=KAIModelRuntimeRegistry.register(lease,this::evictOwnedRuntime);
                    LOCAL_OWNERS.put(key.id(),this);
                    this.proxyOwner=null;
                    this.info=new Info(local.hparams.family(),local.hparams.nMels,local.summary(),runtime.instanceId(),false);
                    System.out.println("[KAI-WHISPER-RESIDENCY] stage=READY model="+key.id()
                            +" retention="+lease.retentionMode()+" pinned="+lease.pinned()
                            +" priority="+lease.priority()+" placement="+d.placement());
                }catch(Exception loadFailure){
                    cleanupFailedOwnerInitialization(loadFailure);
                    throw loadFailure;
                }
            }else{
                if (KAIStandaloneTestScope.active())
                    throw new IllegalStateException("Standalone Task Builder requires local Whisper ownership: " + key.id());
                this.localOwner=null;
                this.proxyOwner=awaitOwner();
                KAILocalResourceResponse r=invoke("whisper.info",Map.of(),new byte[0]);
                if(!r.success())throw new IllegalStateException(r.error());
                this.info=new Info(r.metadata().getOrDefault("family","unknown"),
                        Integer.parseInt(r.metadata().getOrDefault("nMels","80")),
                        r.metadata().getOrDefault("summary",""),proxyOwner.ownerInstanceId(),true);
            }
        }
    }



    private static long gpuHostWorkingSetBytes(long modelBytes){
        long configured=Long.getLong("kai.whisper.gpu.hostWorkingSetBytes",0L);
        if(configured>0L)return configured;
        long mib=1024L*1024L;
        long floor=1280L*mib; // conservative default for GPU-primary medium-class Whisper
        long modelDerived=Math.max(0L,modelBytes)*2L + 256L*mib;
        return Math.max(floor,modelDerived);
    }

    private void cleanupFailedOwnerInitialization(Throwable cause){
        LOCAL_OWNERS.remove(key.id(),this);
        if(evictionRegistration!=null)try{evictionRegistration.close();}catch(Exception ignored){}
        evictionRegistration=null;
        if(server!=null)try{server.close();}catch(Exception ignored){}
        server=null;
        KAIWhisperModel m=local;local=null;
        if(m!=null)try{m.close();}catch(Exception ignored){}
        KAIModelLease failedLease=lease;lease=null;
        if(failedLease!=null)try{failedLease.close();}catch(Exception ignored){}
        localOwner=null;
        localHandleCount.set(0);
        System.err.println("[KAI-WHISPER-RESIDENCY] stage=LOAD_FAILURE_CLEANUP model="+key.id()
                +" leaseReleased="+(failedLease!=null)
                +" runtimeRegistered=false localOwnerRemoved=true cause="
                +(cause==null?"unknown":cause.getClass().getSimpleName()+":"+cause.getMessage()));
    }

    public static KAISharedWhisperRuntime open(Path path){
        try{return new KAISharedWhisperRuntime(path);}
        catch(Exception e){throw e instanceof RuntimeException r?r:new IllegalStateException("Cannot open shared Whisper runtime",e);}
    }

    public Info info(){return info;}
    public KAIWhisperModel localModel(){return localOwner==null?null:localOwner.local;}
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

    public KAIWhisperTranscriber.Result transcribe(File audio,boolean subtitles,Consumer<String> progress)throws Exception{
        if(handleClosed.get())throw new IllegalStateException("Whisper handle is closed: "+key.id());
        KAISharedWhisperRuntime owner=localOwner;
        if(owner!=null&&owner.ownerReady()){
            try(KAIModelUse use=owner.lease.beginTask()){
                return KAIWhisperTranscriber.transcribe(audio,owner.local,subtitles,progress);
            }
        }
        if(owner!=null){
            try(KAISharedWhisperRuntime reopened=open(path)){return reopened.transcribe(audio,subtitles,progress);}
        }
        if(progress!=null)progress.accept("Whisper: delegated to "+proxyOwner.ownerInstanceId());
        byte[] bytes=Files.readAllBytes(audio.toPath());
        KAILocalResourceResponse r=invoke("whisper.transcribe",Map.of("filename",audio.getName(),
                "subtitles",Boolean.toString(subtitles)),bytes);
        if(!r.success())throw new IllegalStateException("Delegated Whisper failed: "+r.error());
        return decode(r.payload());
    }

    private boolean ownerReady(){
        return lease!=null&&lease.isOpen()&&local!=null&&
                (lease.state()==KAIModelResidencyState.CPU_RESIDENT||lease.state()==KAIModelResidencyState.GPU_RESIDENT);
    }

    private KAILocalResourceResponse handleLocal(KAILocalResourceRequest req)throws Exception{
        long t0=System.nanoTime();
        if("whisper.info".equals(req.operation()))
            return KAILocalResourceResponse.ok(req,Map.of("family",local.hparams.family(),
                    "nMels",Integer.toString(local.hparams.nMels),"summary",local.summary()),new byte[0],
                    lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);
        if("whisper.transcribe".equals(req.operation())){
            String suffix=req.meta("filename","audio.wav");
            suffix=suffix.contains(".")?suffix.substring(suffix.lastIndexOf('.')):".wav";
            Path tmp=Files.createTempFile("kai-whisper-proxy-",suffix);
            try{
                Files.write(tmp,req.payload());
                boolean subtitles=Boolean.parseBoolean(req.meta("subtitles","false"));
                KAIWhisperTranscriber.Result result=KAIWhisperTranscriber.transcribe(tmp.toFile(),local,subtitles,null);
                return KAILocalResourceResponse.ok(req,Map.of("backend",result.backend),encode(result),
                        lease.runtime().instanceId(),lease.runtime().runtimeId(),System.nanoTime()-t0);
            }finally{Files.deleteIfExists(tmp);}
        }
        return KAILocalResourceResponse.error(req,"UNSUPPORTED_OPERATION",lease.runtime().instanceId(),
                lease.runtime().runtimeId(),System.nanoTime()-t0);
    }

    private KAILocalResourceResponse invoke(String op,Map<String,String> meta,byte[] payload){
        proxyOwner=KAIModelResidencyManager.find(key).orElse(proxyOwner);
        return KAILocalResourceClient.invoke(proxyOwner,KAILocalResourceRequest.of(key.id(),op,meta,payload));
    }

    private KAIModelResidency awaitOwner(){
        long deadline=System.nanoTime()+Math.max(5000L,Long.getLong("kai.resource.owner.wait.ms",180000L))*1_000_000L;
        do{
            KAIModelResidency r=KAIModelResidencyManager.find(key).orElse(null);
            if(r!=null&&(r.state()==KAIModelResidencyState.CPU_RESIDENT||r.state()==KAIModelResidencyState.GPU_RESIDENT)
                    &&r.hasLocalEndpoint()&&"KAI_LOCAL_IPC_V2".equals(r.localEndpointProtocol()))return r;
            try{Thread.sleep(100);}catch(InterruptedException e){Thread.currentThread().interrupt();break;}
        }while(System.nanoTime()<deadline);
        throw new IllegalStateException("Whisper owner did not become ready: "+key.id());
    }

    private static byte[] encode(KAIWhisperTranscriber.Result r){
        try{
            ByteArrayOutputStream b=new ByteArrayOutputStream();DataOutputStream o=new DataOutputStream(b);
            o.writeUTF(r.text);o.writeUTF(r.language);o.writeUTF(r.backend);o.writeInt(r.encoderFrames);o.writeInt(r.generatedTokens);
            o.writeInt(r.segmentCount);o.writeDouble(r.audioDurationSeconds);o.writeDouble(r.segmentOverlapSeconds);
            o.writeDouble(r.frontendMs);o.writeDouble(r.encoderMs);o.writeDouble(r.crossKvMs);o.writeDouble(r.decodeMs);o.writeDouble(r.totalMs);
            o.writeInt(r.subtitleCues.size());for(KAIWhisperSubtitleCue c:r.subtitleCues){o.writeDouble(c.startSeconds);o.writeDouble(c.endSeconds);o.writeUTF(c.text);}o.flush();return b.toByteArray();
        }catch(IOException e){throw new IllegalStateException(e);}
    }

    private static KAIWhisperTranscriber.Result decode(byte[] p){
        try{
            DataInputStream in=new DataInputStream(new ByteArrayInputStream(p));String text=in.readUTF(),lang=in.readUTF(),backend=in.readUTF();
            int frames=in.readInt(),tokens=in.readInt(),segments=in.readInt();double dur=in.readDouble(),overlap=in.readDouble(),frontend=in.readDouble(),encoder=in.readDouble(),cross=in.readDouble(),decode=in.readDouble(),total=in.readDouble();
            int n=in.readInt();ArrayList<KAIWhisperSubtitleCue> cues=new ArrayList<>(n);for(int i=0;i<n;i++)cues.add(new KAIWhisperSubtitleCue(in.readDouble(),in.readDouble(),in.readUTF()));
            return new KAIWhisperTranscriber.Result(text,lang,backend,frames,tokens,segments,dur,overlap,frontend,encoder,cross,decode,total,cues);
        }catch(IOException e){throw new IllegalStateException(e);}
    }

    private void evictOwnedRuntime(){
        LOCAL_OWNERS.remove(key.id(),this);
        if(server!=null)try{server.close();}catch(Exception ignored){}
        server=null;
        KAIWhisperModel m=local;local=null;
        if(m!=null)try{m.close();}catch(Exception ignored){}
        System.out.println("[KAI-WHISPER-RESIDENCY] stage=UNLOADED model="+key.id());
    }

    @Override public void close(){
        if(!handleClosed.compareAndSet(false,true))return;
        KAISharedWhisperRuntime owner=localOwner;
        if(owner==null)return;
        int handles=Math.max(0,owner.localHandleCount.decrementAndGet());
        if(owner.localHandleCount.get()<0)owner.localHandleCount.set(0);
        KAIModelRetentionMode mode=owner.lease==null?KAIModelRetentionMode.CACHED:owner.lease.retentionMode();
        boolean evicted=false;
        if(handles==0&&mode==KAIModelRetentionMode.TRANSIENT&&owner.lease!=null&&owner.lease.canEvict())
            evicted=KAIModelRuntimeRegistry.evictLocal(key.id());
        System.out.println("[KAI-WHISPER-RESIDENCY] stage=HANDLE_CLOSE model="+key.id()
                +" retention="+mode+" handles="+handles+" transientEvicted="+evicted);
    }
}
