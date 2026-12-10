package cl.mc3d.kai.kokoro;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaKokoroSession;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaKokoroWorkspace;
import java.util.LinkedHashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

import static cl.mc3d.kai.kokoro.KAIKokoroMath.*;

/**
 * V6.37.0 resident CUDA graph segment for the Java Kokoro port.
 *
 * <p>AVVA remains the graph/liveness authority. KAI-Engine owns the CUDA
 * context, immutable resident weights and a reusable best-fit VRAM workspace.
 * Every temporary activation is acquired before its producer and released
 * immediately after its last consumer has been enqueued on the same serialized
 * CUDA lane. Physical VRAM therefore follows peak graph liveness instead of
 * the historical number of tensors created by the request.</p>
 *
 * <p>The caller owns request-level fallback. Any exception from this class is
 * considered a CUDA-attempt failure: the current CUDA result is discarded and
 * the whole synthesis request is re-run through CPU_REFERENCE/CPU_FASTPATH.</p>
 */
final class KAIKokoroCudaResidentGraph implements AutoCloseable {
    static final String BACKEND = "CUDA_RESIDENT_ALBERT_GENERATOR_CPU_MIDPIPE_V6.37.0";

    record Spectral(float[][] magnitude, float[][] phase, long wallNs,
                    long residentBytes, int residentWeights, int residentActivations,
                    long queuedKernels, long synchronizations) {}

    record WarmupInfo(boolean ready, boolean reused, int targetTokens, int generatorInputTime,
                      long wallMs, long residentBytes, long weightBytes, long pooledBytes,
                      int residentWeights, int pooledBuffers, long queuedKernels, long synchronizations) {}

    private record D(PhoenixCudaBuffer buffer, int channels, int time, String key) {
        int elements() { return Math.multiplyExact(channels, time); }
    }

    private Map<String,KAIKokoroTensor> tensors;
    private KAIKokoroConfig cfg;
    private final Object lock = new Object();
    private final AtomicLong requestSequence = new AtomicLong();
    private final Set<String> liveKeys = new LinkedHashSet<>();
    private final Map<String,PhoenixCudaBuffer> liveBuffers = new java.util.LinkedHashMap<>();
    private PhoenixCudaKokoroSession session;
    private volatile boolean warmupReady;
    private volatile boolean closed;

    KAIKokoroCudaResidentGraph(Map<String,KAIKokoroTensor> tensors, KAIKokoroConfig cfg) {
        this.tensors = tensors;
        this.cfg = cfg;
    }

    boolean requested() {
        return Boolean.parseBoolean(System.getProperty("kai.kokoro.cuda.resident", "true"));
    }

    boolean ready() {
        synchronized (lock) { return !closed && session != null; }
    }

    boolean closed() {
        synchronized (lock) { return closed; }
    }

    long residentBytes() {
        synchronized (lock) { return session == null ? 0L : Math.max(0L, session.residentBytes()); }
    }

    boolean hostReferencesReleased() {
        synchronized (lock) { return closed && tensors == null && cfg == null; }
    }

    String status() {
        synchronized (lock) {
            if (!requested()) return "DISABLED_BY_PROPERTY";
            if (closed) return "CLOSED";
            if (session == null) return "PENDING_LAZY_INIT";
            return "READY device=" + session.deviceName()
                    + " driver=" + session.driverVersion()
                    + " residentMiB=" + mib(session.residentBytes())
                    + " weightMiB=" + mib(session.weightBytes())
                    + " poolMiB=" + mib(session.pooledResidentBytes())
                    + " live=" + session.liveActivations()
                    + " poolBuffers=" + session.pooledBuffers();
        }
    }

    boolean warmed() {
        synchronized (lock) { return !closed && warmupReady && session != null; }
    }

    /**
     * V6.45.4 explicit CUDA warmup. This is intentionally not a speech
     * synthesis: it primes the resident ALBERT + generator CUDA graph with
     * synthetic tensors, uploads the exact weights used by the real graph,
     * grows the liveness pool to a representative first-chunk geometry, and
     * discards the spectral result before any ISTFT/audio publication.
     */
    WarmupInfo warmup(int requestedTokens, int requestedGeneratorInputTime) {
        if (!requested()) {
            return new WarmupInfo(false, false, 0, 0, 0L, 0L, 0L, 0L, 0, 0, 0L, 0L);
        }
        synchronized (lock) {
            ensureOpen();
            PhoenixCudaKokoroSession s = ensureSession();
            int maxPosition = req(tensors, "bert.embeddings.position_embeddings.weight").dim(0);
            int maxTokens = Math.max(1, Math.min(cfg.contextLength - 1, maxPosition));
            int targetTokens = Math.max(1, Math.min(Math.max(8, requestedTokens), maxTokens));
            int targetGeneratorInputTime = Math.max(64, Math.min(Math.max(64, requestedGeneratorInputTime), 4096));
            if (warmupReady) {
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-WARMUP]",
                        "stage=REUSE targetTokens=" + targetTokens +
                        " generatorInputTime=" + targetGeneratorInputTime +
                        " residentMiB=" + mib(s.residentBytes()) +
                        " weightMiB=" + mib(s.weightBytes()) +
                        " poolMiB=" + mib(s.pooledResidentBytes()) +
                        " weights=" + s.residentWeights() + " poolBuffers=" + s.pooledBuffers());
                return snapshotWarmup(true, targetTokens, targetGeneratorInputTime, 0L, s);
            }

            long started = System.nanoTime();
            KAIKokoroLog.out("[KAI-KOKORO-CUDA-WARMUP]",
                    "stage=BEGIN targetTokens=" + targetTokens +
                    " generatorInputTime=" + targetGeneratorInputTime +
                    " policy=SYNTHETIC_GRAPH_NO_AUDIO");
            try {
                int[] ids = new int[targetTokens];
                albert(ids);

                KAIKokoroTensor up0 = weightTensor(tensors, "decoder.generator.ups.0");
                int xChannels = up0.dim(0);
                float[][] x = new float[xChannels][targetGeneratorInputTime];
                float[] style = new float[128];
                int upScale = 1;
                for (int u : cfg.upsampleRates) upScale = Math.multiplyExact(upScale, Math.max(1, u));
                int harTime = Math.addExact(Math.multiplyExact(targetGeneratorInputTime, upScale), 1);
                int harChannels = (cfg.istftNfft / 2 + 1) * 2;
                float[][] har = new float[harChannels][harTime];
                generator(x, style, har);

                s.synchronize("kokoro-explicit-warmup");
                warmupReady = true;
                long wallMs = java.util.concurrent.TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started);
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-WARMUP]",
                        "stage=READY targetTokens=" + targetTokens +
                        " generatorInputTime=" + targetGeneratorInputTime +
                        " wallMs=" + wallMs +
                        " residentMiB=" + mib(s.residentBytes()) +
                        " weightMiB=" + mib(s.weightBytes()) +
                        " poolMiB=" + mib(s.pooledResidentBytes()) +
                        " weights=" + s.residentWeights() +
                        " poolBuffers=" + s.pooledBuffers() +
                        " queuedKernels=" + s.queuedKernels() +
                        " syncs=" + s.synchronizations() +
                        " audioGenerated=false");
                return snapshotWarmup(false, targetTokens, targetGeneratorInputTime, wallMs, s);
            } catch (Throwable failure) {
                warmupReady = false;
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-WARMUP]",
                        "stage=FAILED targetTokens=" + targetTokens +
                        " generatorInputTime=" + targetGeneratorInputTime +
                        " reason=" + failure.getClass().getSimpleName() + ": " + String.valueOf(failure.getMessage()) +
                        " action=RESET_AND_ALLOW_LAZY_SYNTHESIS");
                if (session != null) resetAfterFailure(failure);
                throw failure instanceof CudaFailure cf ? cf
                        : new CudaFailure("Kokoro explicit CUDA warmup failed", failure);
            }
        }
    }

    private WarmupInfo snapshotWarmup(boolean reused, int targetTokens, int targetGeneratorInputTime,
                                      long wallMs, PhoenixCudaKokoroSession s) {
        return new WarmupInfo(true, reused, targetTokens, targetGeneratorInputTime, wallMs,
                s.residentBytes(), s.weightBytes(), s.pooledResidentBytes(),
                s.residentWeights(), s.pooledBuffers(), s.queuedKernels(), s.synchronizations());
    }

    /**
     * V6.37.0 ALBERT resident path. Embedding lookup remains on CPU because it
     * is a small indexed gather; the embedding tensor is uploaded once and
     * LayerNorm -> hidden mapping -> all shared ALBERT layers execute in CUDA.
     * The final [tokens,hidden] result is the only D2H boundary.
     */
    float[][] albert(int[] ids) {
        if (!requested()) throw new IllegalStateException("Kokoro resident CUDA disabled by property");
        if (ids == null || ids.length == 0) throw new IllegalArgumentException("Kokoro ALBERT ids are empty");

        KAIKokoroTensor ww=req(tensors,"bert.embeddings.word_embeddings.weight");
        KAIKokoroTensor pw=req(tensors,"bert.embeddings.position_embeddings.weight");
        KAIKokoroTensor tw=req(tensors,"bert.embeddings.token_type_embeddings.weight");
        int tokens=ids.length, embedding=ww.dim(1);
        float[] embeddingHost=new float[Math.multiplyExact(tokens,embedding)];
        for(int i=0;i<tokens;i++){
            int row=i*embedding;
            for(int c=0;c<embedding;c++) {
                embeddingHost[row+c]=ww.get2(ids[i],c)+pw.get2(i,c)+tw.get2(0,c);
            }
        }

        synchronized(lock){
            ensureOpen();
            PhoenixCudaKokoroSession s=ensureSession();
            long request=requestSequence.incrementAndGet();
            String requestId="kokoro-albert-"+request;
            long started=System.nanoTime();
            KAIKokoroGpuArbiter.Snapshot arbiterBefore=KAIKokoroGpuArbiter.snapshot();
            liveKeys.clear(); liveBuffers.clear();
            s.beginRequest(requestId);
            try{
                PhoenixCudaBuffer x0=alloc("albert.embedding",embeddingHost.length);
                s.copyFrom(embeddingHost,x0);
                PhoenixCudaBuffer xNorm=layerNormAffine("albert.embedding.norm",x0,
                        "bert.embeddings.LayerNorm.weight","bert.embeddings.LayerNorm.bias",
                        tokens,embedding,1e-12f,true);

                KAIKokoroTensor mapW=req(tensors,"bert.encoder.embedding_hidden_mapping_in.weight");
                int hidden=mapW.dim(0);
                PhoenixCudaBuffer x=linearRows("albert.hidden.mapping",xNorm,
                        "bert.encoder.embedding_hidden_mapping_in.weight",
                        "bert.encoder.embedding_hidden_mapping_in.bias",
                        tokens,embedding,hidden,true);

                String p="bert.encoder.albert_layer_groups.0.albert_layers.0";
                for(int layer=0;layer<cfg.bertLayers;layer++){
                    arbiterCheckpoint("albert.layer."+layer);
                    String lp="albert.layer."+layer;
                    PhoenixCudaBuffer q=linearRows(lp+".q",x,p+".attention.query.weight",p+".attention.query.bias",
                            tokens,hidden,hidden,false);
                    PhoenixCudaBuffer k=linearRows(lp+".k",x,p+".attention.key.weight",p+".attention.key.bias",
                            tokens,hidden,hidden,false);
                    PhoenixCudaBuffer v=linearRows(lp+".v",x,p+".attention.value.weight",p+".attention.value.bias",
                            tokens,hidden,hidden,false);

                    int scoreElements=Math.multiplyExact(Math.multiplyExact(tokens,cfg.bertHeads),tokens);
                    PhoenixCudaBuffer scores=alloc(lp+".scores",scoreElements);
                    PhoenixCudaBuffer attention=alloc(lp+".attention",Math.multiplyExact(tokens,hidden));
                    s.selfAttentionNoSync(q,k,v,scores,attention,tokens,hidden,cfg.bertHeads);
                    releaseKey(lp+".q"); releaseKey(lp+".k"); releaseKey(lp+".v"); releaseKey(lp+".scores");

                    PhoenixCudaBuffer dense=linearRows(lp+".attention.dense",attention,
                            p+".attention.dense.weight",p+".attention.dense.bias",
                            tokens,hidden,hidden,true);
                    PhoenixCudaBuffer attnResidual=alloc(lp+".attention.residual",Math.multiplyExact(tokens,hidden));
                    s.residualNoSync(dense,x,attnResidual,Math.multiplyExact(tokens,hidden));
                    releaseKey(lp+".attention.dense"); releaseKey(keyOf(x));
                    PhoenixCudaBuffer a=layerNormAffine(lp+".attention.norm",attnResidual,
                            p+".attention.LayerNorm.weight",p+".attention.LayerNorm.bias",
                            tokens,hidden,1e-12f,true);

                    KAIKokoroTensor ffnW=req(tensors,p+".ffn.weight");
                    int intermediate=ffnW.dim(0);
                    PhoenixCudaBuffer ff=linearRows(lp+".ffn",a,p+".ffn.weight",p+".ffn.bias",
                            tokens,hidden,intermediate,false);
                    s.geluInPlaceNoSync(ff,Math.multiplyExact(tokens,intermediate));
                    PhoenixCudaBuffer ffOut=linearRows(lp+".ffn.output",ff,
                            p+".ffn_output.weight",p+".ffn_output.bias",
                            tokens,intermediate,hidden,true);
                    PhoenixCudaBuffer ffResidual=alloc(lp+".ffn.residual",Math.multiplyExact(tokens,hidden));
                    s.residualNoSync(ffOut,a,ffResidual,Math.multiplyExact(tokens,hidden));
                    releaseKey(lp+".ffn.output"); releaseKey(keyOf(a));
                    x=layerNormAffine(lp+".full.norm",ffResidual,
                            p+".full_layer_layer_norm.weight",p+".full_layer_layer_norm.bias",
                            tokens,hidden,1e-12f,true);
                }

                arbiterCheckpoint("albert.download");
                float[] flat=s.download(x,Math.multiplyExact(tokens,hidden));
                releaseKey(keyOf(x));
                float[][] out=unflatten(flat,tokens,hidden);
                long wall=System.nanoTime()-started;
                PhoenixCudaKokoroWorkspace ws=s.workspace();
                long poolBeforeTrim=s.pooledResidentBytes();
                long trimmed=s.trimFreeActivations(workspaceRetainBytes());
                s.endRequest(requestId);
                KAIKokoroGpuArbiter.Snapshot arbiterDelta=KAIKokoroGpuArbiter.snapshot().delta(arbiterBefore);
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-ALBERT]",
                        "stage=ALBERT_COMPLETE request="+request+
                        " tokens="+tokens+" hidden="+hidden+" layers="+cfg.bertLayers+" heads="+cfg.bertHeads+
                        " wall.ms="+String.format(Locale.ROOT,"%.3f",wall/1e6)+
                        " residentMiB="+mib(s.residentBytes())+
                        " weightMiB="+mib(s.weightBytes())+
                        " poolMiB="+mib(s.pooledResidentBytes())+
                        " poolBeforeTrimMiB="+mib(poolBeforeTrim)+
                        " trimmedMiB="+mib(trimmed)+
                        " peakLive="+ws.requestPeakLiveActivations()+
                        " peakLiveMiB="+mib(ws.requestPeakLiveBytes())+
                        " poolBuffers="+s.pooledBuffers()+
                        " reuses="+s.pooledReuses()+
                        " syncs="+s.synchronizations()+
                        " arbiterYields="+arbiterDelta.kokoroYields()+
                        " arbiterWaitMs="+arbiterDelta.waitMillis()+
                        " llamaWindows="+arbiterDelta.llamaWindows()+
                        " boundary=CPU_EMBEDDING__CUDA_ALBERT__CPU_BERT_PROJECTION");
                return out;
            }catch(Throwable failure){
                try{s.releaseAllActivations();}catch(Throwable ignored){}
                liveKeys.clear(); liveBuffers.clear();
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-ALBERT]",
                        "stage=REQUEST_FAILED request="+request+" reason="+failure.getClass().getSimpleName()+": "+String.valueOf(failure.getMessage()));
                resetAfterFailure(failure);
                throw new CudaFailure("Resident Kokoro CUDA ALBERT failed",failure);
            }
        }
    }

    private PhoenixCudaBuffer linearRows(String key,PhoenixCudaBuffer input,String weightKey,String biasKey,
            int rows,int inFeatures,int outFeatures,boolean consumeInput){
        arbiterCheckpoint("linear."+key);
        KAIKokoroTensor w=req(tensors,weightKey),b=biasKey==null?null:tensors.get(biasKey);
        if(w.dim(0)!=outFeatures||w.dim(1)!=inFeatures)
            throw new IllegalStateException("Kokoro CUDA Linear shape at "+weightKey+": "+w.dim(0)+"x"+w.dim(1)+
                    " expected "+outFeatures+"x"+inFeatures);
        PhoenixCudaBuffer rw=session.residentWeight("weight:"+weightKey,w.data());
        PhoenixCudaBuffer rb=b==null?null:session.residentWeight("bias:"+biasKey,b.data());
        PhoenixCudaBuffer out=alloc(key,Math.multiplyExact(rows,outFeatures));
        session.linearRowsNoSync(input,rw,rb,out,rows,inFeatures,outFeatures);
        if(consumeInput) releaseKey(keyOf(input));
        return out;
    }

    private PhoenixCudaBuffer layerNormAffine(String key,PhoenixCudaBuffer input,String gammaKey,String betaKey,
            int rows,int cols,float eps,boolean consumeInput){
        arbiterCheckpoint("layerNorm."+key);
        KAIKokoroTensor gamma=req(tensors,gammaKey),beta=req(tensors,betaKey);
        PhoenixCudaBuffer rg=session.residentWeight("weight:"+gammaKey,gamma.data());
        PhoenixCudaBuffer rb=session.residentWeight("bias:"+betaKey,beta.data());
        PhoenixCudaBuffer out=alloc(key,Math.multiplyExact(rows,cols));
        session.layerNormRowsAffineNoSync(input,rg,rb,out,rows,cols,eps);
        if(consumeInput) releaseKey(keyOf(input));
        return out;
    }

    private String keyOf(PhoenixCudaBuffer buffer){
        for(Map.Entry<String,PhoenixCudaBuffer> e:liveBuffers.entrySet()){
            if(e.getValue()==buffer) return e.getKey();
        }
        throw new IllegalStateException("Kokoro CUDA live key not found for buffer");
    }


    /**
     * Executes the heavy generator segment on one resident CUDA session. x and
     * har are the only H2D request boundaries. magnitude and phase are the only
     * D2H result boundaries while STFT/ISTFT remain the certified CPU reference.
     */
    Spectral generator(float[][] xHost, float[] styleHost, float[][] harHost) {
        if (!requested()) throw new IllegalStateException("Kokoro resident CUDA disabled by property");
        if (xHost == null || xHost.length == 0 || xHost[0].length == 0) throw new IllegalArgumentException("Empty Kokoro generator input");
        if (harHost == null || harHost.length == 0 || harHost[0].length == 0) throw new IllegalArgumentException("Empty Kokoro harmonic spectrogram");
        if (styleHost == null || styleHost.length != 128) throw new IllegalArgumentException("Kokoro decoder style must have 128 floats");

        synchronized (lock) {
            ensureOpen();
            PhoenixCudaKokoroSession s = ensureSession();
            final long request = requestSequence.incrementAndGet();
            final String requestId = "kokoro-generator-" + request;
            final long started = System.nanoTime();
            KAIKokoroGpuArbiter.Snapshot arbiterBefore = KAIKokoroGpuArbiter.snapshot();
            liveKeys.clear(); liveBuffers.clear();
            s.beginRequest(requestId);
            KAIKokoroGpuArbiter.generatorRequestBegin();
            try {
                PhoenixCudaBuffer style = alloc("request.style", styleHost.length);
                s.copyFrom(styleHost, style);
                D x = upload("request.x", xHost);
                D har = upload("request.har", harHost);

                int resIndex = 0;
                for (int i=0;i<cfg.upsampleRates.length;i++) {
                    arbiterCheckpoint("generator.stage."+i);
                    x = leaky("generator.leaky."+i, x, .1f, true);

                    int strideF0=1;
                    for(int z=i+1;z<cfg.upsampleRates.length;z++) strideF0*=cfg.upsampleRates[z];
                    KAIKokoroTensor nw=req(tensors,"decoder.generator.noise_convs."+i+".weight");
                    int kernel=nw.dim(2);
                    int pad=i+1<cfg.upsampleRates.length?(strideF0+1)/2:0;
                    D xs=conv("generator.noiseConv."+i,"decoder.generator.noise_convs."+i,
                            har,Math.max(1,strideF0),pad,1,1,false);
                    xs=genAdaBlock("generator.noiseRes."+i,"decoder.generator.noise_res."+i,xs,style,false);

                    int k=cfg.upsampleKernelSizes[i],u=cfg.upsampleRates[i];
                    x=convT("generator.upsample."+i,"decoder.generator.ups."+i,x,u,(k-u)/2,0,1,1,true);
                    if(i==cfg.upsampleRates.length-1) x=reflectionPadLeftOne("generator.reflectionPad",x,true);

                    int n=Math.min(x.time(),xs.time());
                    x=crop("generator.sourceCrop.x."+i,x,n,true);
                    xs=crop("generator.sourceCrop.s."+i,xs,n,true);
                    x=add("generator.sourceAdd."+i,x,xs,1f,true,true);

                    D resblockInput=x; // all parallel residual blocks consume the same input
                    D sum=null;
                    for(int j=0;j<cfg.resblockKernelSizes.length;j++) {
                        D r=genAdaBlock("generator.resblock."+i+"."+j,
                                "decoder.generator.resblocks."+(resIndex++),resblockInput,style,true);
                        if(sum==null) sum=r;
                        else {
                            int m=Math.min(sum.time(),r.time());
                            sum=crop("generator.resblockSum.cropA."+i+"."+j,sum,m,true);
                            r=crop("generator.resblockSum.cropB."+i+"."+j,r,m,true);
                            float scale=(j==cfg.resblockKernelSizes.length-1)?(1f/cfg.resblockKernelSizes.length):1f;
                            sum=add("generator.resblockSum."+i+"."+j,sum,r,scale,true,true);
                        }
                    }
                    release(resblockInput);
                    x=sum;
                }

                // har and style have no consumers past the AdaIN/resblock body.
                release(har);
                releaseKey("request.style");

                x=leaky("generator.postLeaky",x,.01f,true);
                x=conv("generator.convPost","decoder.generator.conv_post",x,1,3,1,1,true);

                int bins=cfg.istftNfft/2+1;
                if(x.channels()<bins*2) throw new IllegalStateException("Kokoro CUDA conv_post channels="+x.channels()+" expectedAtLeast="+(bins*2));
                int outTime=x.time();
                int plane=Math.multiplyExact(bins,outTime);
                PhoenixCudaBuffer magRaw=alloc("generator.mag.raw",plane);
                PhoenixCudaBuffer phaseRaw=alloc("generator.phase.raw",plane);
                s.copyDeviceToDeviceNoSync(x.buffer(),0,magRaw,0,plane);
                s.copyDeviceToDeviceNoSync(x.buffer(),plane,phaseRaw,0,plane);
                release(x);

                PhoenixCudaBuffer mag=alloc("generator.mag.exp",plane);
                s.expNoSync(magRaw,mag,plane);
                releaseKey("generator.mag.raw");
                PhoenixCudaBuffer phase=alloc("generator.phase.sin",plane);
                s.sinNoSync(phaseRaw,phase,plane);
                releaseKey("generator.phase.raw");

                arbiterCheckpoint("generator.download.magnitude");
                float[] magFlat=s.download(mag,plane);
                releaseKey("generator.mag.exp");
                arbiterCheckpoint("generator.download.phase");
                float[] phaseFlat=s.download(phase,plane);
                releaseKey("generator.phase.sin");

                float[][] magnitude=unflatten(magFlat,bins,outTime);
                float[][] phaseHost=unflatten(phaseFlat,bins,outTime);
                long wall=System.nanoTime()-started;
                PhoenixCudaKokoroWorkspace ws=s.workspace();
                long poolBeforeTrim=s.pooledResidentBytes();
                long retainBytes=workspaceRetainBytes();
                long trimmed=s.trimFreeActivations(retainBytes);
                s.endRequest(requestId);

                KAIKokoroGpuArbiter.Snapshot arbiterDelta=KAIKokoroGpuArbiter.snapshot().delta(arbiterBefore);
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-RESIDENT]",
                        "stage=GENERATOR_COMPLETE request="+request+
                        " input="+xHost.length+"x"+xHost[0].length+
                        " har="+harHost.length+"x"+harHost[0].length+
                        " spectral="+bins+"x"+outTime+
                        " wall.ms="+String.format(Locale.ROOT,"%.3f",wall/1e6)+
                        " residentMiB="+mib(s.residentBytes())+
                        " weightMiB="+mib(s.weightBytes())+
                        " poolMiB="+mib(s.pooledResidentBytes())+
                        " poolBeforeTrimMiB="+mib(poolBeforeTrim)+
                        " trimmedMiB="+mib(trimmed)+
                        " peakLive="+ws.requestPeakLiveActivations()+
                        " peakLiveMiB="+mib(ws.requestPeakLiveBytes())+
                        " peakPoolMiB="+mib(ws.requestPeakPooledResidentBytes())+
                        " poolBuffers="+s.pooledBuffers()+
                        " allocations="+s.pooledAllocations()+
                        " grows="+s.pooledGrows()+
                        " reuses="+s.pooledReuses()+
                        " releases="+s.pooledReleases()+
                        " weights="+s.residentWeights()+" activations="+s.residentActivations()+
                        " queuedKernels="+s.queuedKernels()+" syncs="+s.synchronizations()+
                        " arbiterYields="+arbiterDelta.kokoroYields()+
                        " arbiterWaitMs="+arbiterDelta.waitMillis()+
                        " llamaWindows="+arbiterDelta.llamaWindows()+
                        " boundary=CPU_SOURCE_STFT__CUDA_GENERATOR__CPU_ISTFT"+
                        " workspace=LIVENESS_BEST_FIT_V6.45.0");
                return new Spectral(magnitude,phaseHost,wall,s.residentBytes(),s.residentWeights(),s.residentActivations(),s.queuedKernels(),s.synchronizations());
            } catch (Throwable failure) {
                try { s.releaseAllActivations(); } catch (Throwable ignored) { }
                liveKeys.clear(); liveBuffers.clear();
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-RESIDENT]",
                        "stage=REQUEST_FAILED request="+request+
                        " reason="+failure.getClass().getSimpleName()+": "+String.valueOf(failure.getMessage()));
                resetAfterFailure(failure);
                throw new CudaFailure("Resident Kokoro CUDA generator failed",failure);
            } finally {
                KAIKokoroGpuArbiter.generatorRequestEnd();
            }
        }
    }

    private PhoenixCudaKokoroSession ensureSession() {
        if(session!=null) return session;
        session=PhoenixCudaKokoroSession.open();
        KAIKokoroLog.out("[KAI-KOKORO-CUDA-RESIDENT]",
                "stage=SESSION_READY backend="+BACKEND+
                " device="+session.deviceName()+" driver="+session.driverVersion()+
                " policy=WEIGHTS_RESIDENT_LIVENESS_POOLED_ACTIVATIONS_EXPLICIT_HOST_BOUNDARIES");
        return session;
    }

    private PhoenixCudaBuffer alloc(String key,int elements) {
        if(!liveKeys.add(key)) throw new IllegalStateException("Duplicate live Kokoro CUDA key: "+key);
        try {
            PhoenixCudaBuffer buffer=session.acquireActivation(key,elements);
            liveBuffers.put(key,buffer);
            return buffer;
        } catch(Throwable failure){
            liveKeys.remove(key); liveBuffers.remove(key); throw failure;
        }
    }

    private void releaseKey(String key) {
        if(key==null) return;
        if(!liveKeys.remove(key)) throw new IllegalStateException("Kokoro CUDA logical activation already dead: "+key);
        liveBuffers.remove(key);
        session.releaseActivation(key);
    }

    private void release(D d) { if(d!=null) releaseKey(d.key()); }

    private D upload(String key,float[][] host) {
        arbiterCheckpoint("upload."+key);
        int c=host.length,t=host[0].length;
        float[] flat=flatten(host,c,t);
        PhoenixCudaBuffer b=alloc(key,flat.length);
        session.copyFrom(flat,b);
        return new D(b,c,t,key);
    }

    private D conv(String outKey,String prefix,D x,int stride,int pad,int dilation,int groups,boolean consumeX) {
        arbiterCheckpoint("conv."+outKey);
        KAIKokoroTensor v=weightTensor(tensors,prefix);
        float[] w=effectiveWeight(tensors,prefix);
        KAIKokoroTensor bt=tensors.get(prefix+".bias");
        int out=v.dim(0),inPerGroup=v.dim(1),k=v.dim(2);
        int outT=(x.time()+2*pad-dilation*(k-1)-1)/stride+1;
        if(outT<=0) throw new IllegalStateException("Kokoro CUDA Conv1D invalid output at "+prefix);
        PhoenixCudaBuffer rw=session.residentWeight("weight:"+prefix,w);
        PhoenixCudaBuffer rb=bt==null?null:session.residentWeight("bias:"+prefix,bt.data());
        PhoenixCudaBuffer y=alloc(outKey,Math.multiplyExact(out,outT));
        session.conv1dNoSync(x.buffer(),rw,rb,y,x.channels(),out,inPerGroup,k,x.time(),outT,stride,pad,dilation,groups);
        if(consumeX) release(x);
        return new D(y,out,outT,outKey);
    }

    private D convT(String outKey,String prefix,D x,int stride,int pad,int outPad,int dilation,int groups,boolean consumeX) {
        arbiterCheckpoint("convT."+outKey);
        KAIKokoroTensor v=weightTensor(tensors,prefix);
        float[] w=effectiveWeight(tensors,prefix);
        KAIKokoroTensor bt=tensors.get(prefix+".bias");
        int in=v.dim(0),outPerGroup=v.dim(1),k=v.dim(2),out=outPerGroup*groups;
        if(x.channels()!=in) throw new IllegalStateException("Kokoro CUDA ConvTranspose channels at "+prefix+": x="+x.channels()+" weight.in="+in);
        int outT=(x.time()-1)*stride-2*pad+dilation*(k-1)+outPad+1;
        if(outT<=0) throw new IllegalStateException("Kokoro CUDA ConvTranspose invalid output at "+prefix);
        PhoenixCudaBuffer rw=session.residentWeight("weight:"+prefix,w);
        PhoenixCudaBuffer rb=bt==null?null:session.residentWeight("bias:"+prefix,bt.data());
        PhoenixCudaBuffer y=alloc(outKey,Math.multiplyExact(out,outT));
        session.convTranspose1dNoSync(x.buffer(),rw,rb,y,in,outPerGroup,k,x.time(),outT,stride,pad,dilation,groups);
        if(consumeX) release(x);
        return new D(y,out,outT,outKey);
    }

    private D adain(String outKey,String prefix,D x,PhoenixCudaBuffer style,boolean consumeX) {
        arbiterCheckpoint("adain."+outKey);
        int c=x.channels(),n=x.elements();
        KAIKokoroTensor normW=tensors.get(prefix+".norm.weight"),normB=tensors.get(prefix+".norm.bias");
        PhoenixCudaBuffer nw=normW==null?null:session.residentWeight("weight:"+prefix+".norm.weight",normW.data());
        PhoenixCudaBuffer nb=normB==null?null:session.residentWeight("bias:"+prefix+".norm.bias",normB.data());
        PhoenixCudaBuffer norm=alloc(outKey+".norm",n);
        session.instanceNormNoSync(x.buffer(),nw,nb,norm,c,x.time(),1e-5f);
        if(consumeX) release(x);

        KAIKokoroTensor fcw=req(tensors,prefix+".fc.weight"),fcb=req(tensors,prefix+".fc.bias");
        PhoenixCudaBuffer rw=session.residentWeight("weight:"+prefix+".fc.weight",fcw.data());
        PhoenixCudaBuffer rb=session.residentWeight("bias:"+prefix+".fc.bias",fcb.data());
        PhoenixCudaBuffer affine=alloc(outKey+".affine",2*c);
        session.linearRowsNoSync(style,rw,rb,affine,1,fcw.dim(1),fcw.dim(0));
        PhoenixCudaBuffer gamma=alloc(outKey+".gamma",c);
        PhoenixCudaBuffer beta=alloc(outKey+".beta",c);
        session.copyDeviceToDeviceNoSync(affine,0,gamma,0,c);
        session.copyDeviceToDeviceNoSync(affine,c,beta,0,c);
        releaseKey(outKey+".affine");
        PhoenixCudaBuffer y=alloc(outKey,n);
        session.channelAffineNoSync(norm,gamma,beta,y,c,x.time(),true);
        releaseKey(outKey+".norm");
        releaseKey(outKey+".gamma");
        releaseKey(outKey+".beta");
        return new D(y,c,x.time(),outKey);
    }

    /**
     * AdaIN residual block. When retainInitialInput=true the caller owns the
     * input because parallel resblocks still need it; all internal temporaries
     * are released at their last consumer.
     */
    private D genAdaBlock(String outKey,String prefix,D input,PhoenixCudaBuffer style,boolean retainInitialInput) {
        D z=input;
        boolean protectedInitial=retainInitialInput;
        for(int i=0;i<3;i++) {
            D r=adain(outKey+".adain1."+i,prefix+".adain1."+i,z,style,false);
            float[] alpha1=req(tensors,prefix+".alpha1."+i).data();
            PhoenixCudaBuffer a1=session.residentWeight("weight:"+prefix+".alpha1."+i,alpha1);
            PhoenixCudaBuffer snake1=alloc(outKey+".snake1."+i,r.elements());
            arbiterCheckpoint("snake1."+outKey+"."+i);
            session.snakeNoSync(r.buffer(),a1,snake1,r.channels(),r.time());
            release(r);
            r=new D(snake1,z.channels(),z.time(),outKey+".snake1."+i);
            KAIKokoroTensor v1=weightTensor(tensors,prefix+".convs1."+i);
            int k=v1.dim(2),d=new int[]{1,3,5}[i];
            r=conv(outKey+".conv1."+i,prefix+".convs1."+i,r,1,(k*d-d)/2,d,1,true);
            r=adain(outKey+".adain2."+i,prefix+".adain2."+i,r,style,true);
            float[] alpha2=req(tensors,prefix+".alpha2."+i).data();
            PhoenixCudaBuffer a2=session.residentWeight("weight:"+prefix+".alpha2."+i,alpha2);
            PhoenixCudaBuffer snake2=alloc(outKey+".snake2."+i,r.elements());
            arbiterCheckpoint("snake2."+outKey+"."+i);
            session.snakeNoSync(r.buffer(),a2,snake2,r.channels(),r.time());
            release(r);
            r=new D(snake2,z.channels(),z.time(),outKey+".snake2."+i);
            r=conv(outKey+".conv2."+i,prefix+".convs2."+i,r,1,(k-1)/2,1,1,true);
            int n=Math.min(z.time(),r.time());
            boolean protectedBeforeCrop=protectedInitial;
            D zBeforeCrop=z;
            z=crop(outKey+".residual.cropZ."+i,z,n,!protectedBeforeCrop);
            r=crop(outKey+".residual.cropR."+i,r,n,true);
            // If a protected caller-owned residual needed a crop, consume the
            // temporary cropped copy but retain the original caller buffer.
            boolean consumeZInAdd=!protectedBeforeCrop || !z.key().equals(zBeforeCrop.key());
            z=add(outKey+".residual."+i,z,r,1f,consumeZInAdd,true);
            protectedInitial=false;
        }
        return z;
    }

    private D leaky(String key,D x,float slope,boolean consumeX) {
        arbiterCheckpoint("leaky."+key);
        PhoenixCudaBuffer y=alloc(key,x.elements());
        session.leakyReluNoSync(x.buffer(),y,x.elements(),slope);
        if(consumeX) release(x);
        return new D(y,x.channels(),x.time(),key);
    }

    private D add(String key,D a,D b,float scale,boolean consumeA,boolean consumeB) {
        arbiterCheckpoint("add."+key);
        if(a.channels()!=b.channels()||a.time()!=b.time()) throw new IllegalStateException("Kokoro CUDA add shape mismatch: "+a.channels()+"x"+a.time()+" vs "+b.channels()+"x"+b.time());
        PhoenixCudaBuffer y=alloc(key,a.elements());
        session.addScaledNoSync(a.buffer(),b.buffer(),y,a.elements(),scale);
        if(consumeA) release(a);
        if(consumeB && !b.key().equals(a.key())) release(b);
        return new D(y,a.channels(),a.time(),key);
    }

    private D crop(String key,D x,int time,boolean consumeX) {
        arbiterCheckpoint("crop."+key);
        if(time==x.time()) return x;
        if(time<=0||time>x.time()) throw new IllegalArgumentException("Kokoro CUDA crop time="+time+" source="+x.time());
        PhoenixCudaBuffer y=alloc(key,Math.multiplyExact(x.channels(),time));
        for(int c=0;c<x.channels();c++) {
            session.copyDeviceToDeviceNoSync(x.buffer(),c*x.time(),y,c*time,time);
        }
        if(consumeX) release(x);
        return new D(y,x.channels(),time,key);
    }

    private D reflectionPadLeftOne(String key,D x,boolean consumeX) {
        arbiterCheckpoint("reflect."+key);
        int outT=x.time()+1;
        PhoenixCudaBuffer y=alloc(key,Math.multiplyExact(x.channels(),outT));
        for(int c=0;c<x.channels();c++) {
            int sourceRow=c*x.time(),destRow=c*outT;
            int reflected=sourceRow+Math.min(x.time()-1,1);
            session.copyDeviceToDeviceNoSync(x.buffer(),reflected,y,destRow,1);
            session.copyDeviceToDeviceNoSync(x.buffer(),sourceRow,y,destRow+1,x.time());
        }
        if(consumeX) release(x);
        return new D(y,x.channels(),outT,key);
    }

    private void arbiterCheckpoint(String stage) {
        PhoenixCudaKokoroSession s=session;
        if(s==null || !KAIKokoroGpuArbiter.shouldYieldKokoro()) return;
        KAIKokoroGpuArbiter.yieldToLlama(stage, () -> s.synchronize("llama-priority-"+stage));
    }

    private long workspaceRetainBytes() {
        long mib=Math.max(0L,Long.getLong("kai.kokoro.cuda.workspace.retain.mib",1536L));
        try { return Math.multiplyExact(mib,1024L*1024L); }
        catch(ArithmeticException overflow) { return Long.MAX_VALUE; }
    }

    private void resetAfterFailure(Throwable cause) {
        warmupReady=false;
        PhoenixCudaKokoroSession doomed=session;
        session=null;
        liveKeys.clear(); liveBuffers.clear();
        if(doomed!=null) try { doomed.close(); } catch(Throwable ignored) { }
        KAIKokoroLog.out("[KAI-KOKORO-CUDA-RESIDENT]","stage=SESSION_RESET reason="+
                cause.getClass().getSimpleName()+": "+String.valueOf(cause.getMessage()));
    }

    void reset() {
        synchronized(lock) { resetAfterFailure(new IllegalStateException("explicit-reset")); }
    }

    private static float[] flatten(float[][] x,int rows,int cols) {
        float[] flat=new float[Math.multiplyExact(rows,cols)];
        for(int r=0;r<rows;r++) {
            if(x[r]==null||x[r].length!=cols) throw new IllegalArgumentException("Jagged Kokoro CUDA tensor at row "+r);
            System.arraycopy(x[r],0,flat,r*cols,cols);
        }
        return flat;
    }

    private static float[][] unflatten(float[] flat,int rows,int cols) {
        float[][] out=new float[rows][cols];
        for(int r=0;r<rows;r++) System.arraycopy(flat,r*cols,out[r],0,cols);
        return out;
    }

    private static String mib(long bytes){return String.format(Locale.ROOT,"%.1f",bytes/1048576.0);}
    private void ensureOpen() { if(closed) throw new IllegalStateException("Kokoro resident CUDA graph closed"); }

    @Override public void close() {
        synchronized(lock) {
            if(closed) return;
            closed=true;
            warmupReady=false;
            liveKeys.clear(); liveBuffers.clear();
            PhoenixCudaKokoroSession s=session; session=null;
            if(s!=null) try { s.close(); } catch(Throwable ignored) { }
            tensors=null;
            cfg=null;
        }
    }

    static final class CudaFailure extends RuntimeException {
        CudaFailure(String message,Throwable cause){super(message,cause);}
    }
}
