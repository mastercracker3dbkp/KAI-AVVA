package cl.mc3d.kai.kokoro;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.atomic.AtomicLong;

import static cl.mc3d.kai.kokoro.KAIKokoroMath.*;

/** Kokoro-82M v1.0 hybrid CPU/CUDA inference engine, batch size 1. */
public final class KAIKokoroModel implements AutoCloseable {
    public static final int SAMPLE_RATE=24000;
    private static final float RSQRT2=(float)(1.0/Math.sqrt(2.0));
    private final Path weightsPath;
    private final Path configPath;
    private final KAIKokoroConfig cfg;
    private Map<String,KAIKokoroTensor> t;
    private final AtomicLong synthesisPass = new AtomicLong();
    private final KAIKokoroCudaResidentGraph residentCudaGraph;
    private final long tensorBytes;
    private final long weightNormCacheBytes;
    private volatile boolean closed;
    private volatile CleanupSnapshot cleanupSnapshot=new CleanupSnapshot(false,false,false,false,-1L,-1L);

    public record CleanupSnapshot(boolean modelClosed,boolean cudaSessionClosed,boolean legacyCudaStateReleased,boolean hostReferencesReleased,long weightNormCacheBytesAfter,long cudaResidentBytesAfter) {}

    public record Result(float[] audio,int[] durations,String phonemes,int[] tokenIds,long millis) {}
    public record CudaWarmupInfo(boolean ready,boolean reused,int targetTokens,int generatorInputTime,
                                 long wallMs,long residentBytes,long weightBytes,long pooledBytes,
                                 int residentWeights,int pooledBuffers,long queuedKernels,long synchronizations) {}

    private KAIKokoroModel(Path weightsPath,Path configPath,KAIKokoroConfig cfg,Map<String,KAIKokoroTensor> t,long tensorBytes,long weightNormCacheBytes){
        this.weightsPath=weightsPath;this.configPath=configPath;this.cfg=cfg;this.t=t;
        this.tensorBytes=Math.max(0L,tensorBytes);
        this.weightNormCacheBytes=Math.max(0L,weightNormCacheBytes);
        this.residentCudaGraph=new KAIKokoroCudaResidentGraph(t,cfg);
    }

    public static KAIKokoroModel load(Path weights,Path config) throws IOException {
        KAIKokoroMath.resetCudaState();
        long st=System.nanoTime();
        KAIKokoroConfig c=KAIKokoroConfig.load(config);
        KAIKokoroTorchCheckpoint.Loaded l=KAIKokoroTorchCheckpoint.load(weights);
        LinkedHashMap<String,KAIKokoroTensor> ts=normalizeCheckpointKeys(l.tensors());
        // Validate anchors from all five official sub-state-dicts. Kokoro checkpoints
        // exist both with a root `net` wrapper and without it, and historical
        // state_dicts may carry a per-module `module.` prefix.
        String[] anchors={
            "bert.embeddings.word_embeddings.weight","bert_encoder.weight",
            "predictor.duration_proj.linear_layer.weight","text_encoder.embedding.weight"
        };
        for(String a:anchors) requireAnchor(ts,a);
        if(!hasAny(ts,
                "decoder.generator.conv_post.parametrizations.weight.original1",
                "decoder.generator.conv_post.weight_v",
                "decoder.generator.conv_post.weight")) {
            throw missingAnchor(ts,"decoder.generator.conv_post.(parametrizations.weight.original1|weight_v|weight)");
        }
        Map<String,KAIKokoroTensor> frozen=Map.copyOf(ts);
        int precomputed=KAIKokoroMath.precomputeEffectiveWeights(frozen);
        long tensorBytes=Math.max(0L,l.floatCount())*4L;
        long weightNormCacheBytes=KAIKokoroMath.effectiveWeightCacheBytes(frozen);
        long hostResidentBytes=saturatingAdd(tensorBytes,weightNormCacheBytes);
        long ms=(System.nanoTime()-st)/1_000_000;
        KAIKokoroLog.out("[KAI-KOKORO-LOAD]","PASS tensors="+ts.size()+" floats="+l.floatCount()+" modelMiB="+String.format(java.util.Locale.ROOT,"%.1f",l.floatCount()*4.0/1048576.0)+" weightNormCacheMiB="+String.format(java.util.Locale.ROOT,"%.1f",weightNormCacheBytes/1048576.0)+" hostResidentEstimateMiB="+String.format(java.util.Locale.ROOT,"%.1f",hostResidentBytes/1048576.0)+" ms="+ms+" weightNormPrecomputed="+precomputed+" weights="+weights+" config="+config);
        return new KAIKokoroModel(weights,config,c,frozen,tensorBytes,weightNormCacheBytes);
    }


    private static LinkedHashMap<String,KAIKokoroTensor> normalizeCheckpointKeys(Map<String,KAIKokoroTensor> raw) throws IOException {
        LinkedHashMap<String,KAIKokoroTensor> out=new LinkedHashMap<>();
        int rootStripped=0,moduleStripped=0;
        for(Map.Entry<String,KAIKokoroTensor> e:raw.entrySet()){
            String before=e.getKey();
            String after=canonicalCheckpointKey(before);
            if(!before.equals(after)){
                if(before.startsWith("net.")||before.startsWith("model.")||before.startsWith("state_dict."))rootStripped++;
                if(before.contains(".module.")||before.startsWith("module."))moduleStripped++;
            }
            KAIKokoroTensor prior=out.putIfAbsent(after,e.getValue());
            if(prior!=null && prior!=e.getValue()) throw new IOException("Kokoro checkpoint key collision after normalization: "+before+" -> "+after);
        }
        KAIKokoroLog.out("[KAI-KOKORO-CHECKPOINT]","rawTensors="+raw.size()+" canonicalTensors="+out.size()+
                " rootWrapperNormalized="+rootStripped+" modulePrefixNormalized="+moduleStripped+
                " policy=DIRECT_OR_NET_MODEL_STATE_DICT_PLUS_MODULE_V6.32.0");
        return out;
    }

    private static String canonicalCheckpointKey(String name){
        String k=name;
        boolean changed=true;
        while(changed){
            changed=false;
            for(String wrapper:new String[]{"net.","model.","state_dict."}){
                if(k.startsWith(wrapper) && startsOfficialModule(k.substring(wrapper.length()))){
                    k=k.substring(wrapper.length());changed=true;break;
                }
            }
            if(k.startsWith("module.") && startsOfficialModule(k.substring(7))){k=k.substring(7);changed=true;}
        }
        for(String module:new String[]{"bert","bert_encoder","predictor","text_encoder","decoder"}){
            String p=module+".module.";
            if(k.startsWith(p)){k=module+"."+k.substring(p.length());break;}
        }
        return k;
    }

    private static boolean startsOfficialModule(String k){
        return k.startsWith("bert.")||k.startsWith("bert_encoder.")||k.startsWith("predictor.")||
                k.startsWith("text_encoder.")||k.startsWith("decoder.");
    }

    private static boolean hasAny(Map<String,KAIKokoroTensor> ts,String...names){
        for(String n:names)if(ts.containsKey(n))return true;return false;
    }

    private static void requireAnchor(Map<String,KAIKokoroTensor> ts,String anchor) throws IOException {
        if(!ts.containsKey(anchor))throw missingAnchor(ts,anchor);
    }

    private static IOException missingAnchor(Map<String,KAIKokoroTensor> ts,String anchor){
        LinkedHashMap<String,Integer> roots=new LinkedHashMap<>();
        int shown=0;StringBuilder sample=new StringBuilder();
        for(String k:ts.keySet()){
            String root=k;int dot=k.indexOf('.');if(dot>0)root=k.substring(0,dot);roots.merge(root,1,Integer::sum);
            if(shown++<12){if(sample.length()>0)sample.append(", ");sample.append(k);}
        }
        return new IOException("Kokoro checkpoint missing required tensor: "+anchor+
                " ; roots="+roots+" ; sampleKeys=["+sample+"]");
    }

    public KAIKokoroConfig config(){return cfg;}
    public int tensorCount(){return t==null?0:t.size();}
    public Path weightsPath(){return weightsPath;}
    public long tensorBytes(){return tensorBytes;}
    public long weightNormCacheBytes(){return weightNormCacheBytes;}
    public long hostResidentBytesEstimate(){return saturatingAdd(tensorBytes,weightNormCacheBytes);}
    private static long saturatingAdd(long a,long b){a=Math.max(0L,a);b=Math.max(0L,b);return Long.MAX_VALUE-a<b?Long.MAX_VALUE:a+b;}

    public String describe(){return "Kokoro-82M CUDA_RESIDENT_WITH_CPU_FALLBACK tensors="+tensorCount()+" vocab="+cfg.vocab.size()+" context="+cfg.contextLength+" sampleRate="+SAMPLE_RATE+" residentCuda="+residentCudaGraph.status();}
    public boolean residentCudaRequested(){return residentCudaGraph.requested();}
    public boolean residentCudaWarmed(){return residentCudaGraph.warmed();}
    public String residentCudaStatus(){return residentCudaGraph.status();}
    public CudaWarmupInfo warmupCuda(int targetTokens,int generatorInputTime){
        if(closed)throw new IllegalStateException("Kokoro model is closed");
        KAIKokoroCudaResidentGraph.WarmupInfo w=residentCudaGraph.warmup(targetTokens,generatorInputTime);
        return new CudaWarmupInfo(w.ready(),w.reused(),w.targetTokens(),w.generatorInputTime(),
                w.wallMs(),w.residentBytes(),w.weightBytes(),w.pooledBytes(),
                w.residentWeights(),w.pooledBuffers(),w.queuedKernels(),w.synchronizations());
    }
    CleanupSnapshot cleanupSnapshot(){return cleanupSnapshot;}

    /**
     * V6.45.13 two-stage synthesis contract. Preparation performs ALBERT plus
     * the CPU mid-pipeline and source STFT; rendering owns the resident CUDA
     * generator and final ISTFT. A prepared object is immutable to callers and
     * may safely cross from the TTS preparation worker to the ordered render
     * worker.
     */
    public static final class PreparedSynthesis {
        private final String phonemes;
        private final float[] voiceStyle;
        private final double speed;
        private final long pass;
        private final boolean warm;
        private final String warmSource;
        private final boolean residentGenerator;
        private final String backend;
        private final int[] tokenIds;
        private final int[] durations;
        private final GeneratorPrepared generator;
        private final KAIKokoroProfiler.Stats profile;
        private final long prepareNs;

        private PreparedSynthesis(String phonemes,float[] voiceStyle,double speed,long pass,boolean warm,String warmSource,
                boolean residentGenerator,String backend,int[] tokenIds,int[] durations,GeneratorPrepared generator,
                KAIKokoroProfiler.Stats profile,long prepareNs){
            this.phonemes=phonemes;
            this.voiceStyle=voiceStyle.clone();
            this.speed=speed;
            this.pass=pass;
            this.warm=warm;
            this.warmSource=warmSource;
            this.residentGenerator=residentGenerator;
            this.backend=backend;
            this.tokenIds=tokenIds;
            this.durations=durations;
            this.generator=generator;
            this.profile=profile;
            this.prepareNs=prepareNs;
        }

        public String phonemes(){return phonemes;}
        public int tokenCount(){return tokenIds.length;}
        public long prepareMillis(){return prepareNs/1_000_000L;}
        public boolean residentGenerator(){return residentGenerator;}
    }

    private record GeneratorPrepared(float[][] x,float[] style,float[][] harmonicSpectral) {}

    public Result synthesizePhonemes(String phonemes,float[] voiceStyle,double speed){
        return synthesizePrepared(preparePhonemes(phonemes,voiceStyle,speed));
    }

    /** Prepare one phoneme sequence through ALBERT + CPU mid-pipeline. */
    public PreparedSynthesis preparePhonemes(String phonemes,float[] voiceStyle,double speed){
        if(closed)throw new IllegalStateException("Kokoro model is closed");
        if(voiceStyle==null||voiceStyle.length!=256)throw new IllegalArgumentException("Kokoro voice style must have 256 floats");
        if(!(speed>0.05&&speed<8))throw new IllegalArgumentException("Kokoro speed out of range: "+speed);
        long pass=synthesisPass.incrementAndGet();
        boolean cudaPrewarmed=residentCudaGraph.warmed();
        boolean warm=pass>1||cudaPrewarmed;
        String warmSource=cudaPrewarmed?"CUDA_EXPLICIT_WARMUP":(pass>1?"PRIOR_SYNTHESIS":"COLD");

        if(residentCudaGraph.requested()){
            try{
                return prepareAttempt(phonemes,voiceStyle,speed,pass,warm,warmSource,true,KAIKokoroCudaResidentGraph.BACKEND);
            }catch(KAIKokoroCudaResidentGraph.CudaFailure cudaFailure){
                KAIKokoroLog.out("[KAI-KOKORO-CUDA-FALLBACK]","stage=PREPARE_BEGIN pass="+pass+
                        " reason="+cudaFailure.getClass().getSimpleName()+": "+String.valueOf(cudaFailure.getMessage())+
                        " policy=DISCARD_PARTIAL_AND_RESTART_FULL_REQUEST_CPU");
                return prepareAttempt(phonemes,voiceStyle,speed,pass,warm,warmSource,false,"CPU_FALLBACK_AFTER_CUDA_FAILURE_V6.45.13");
            }
        }
        return prepareAttempt(phonemes,voiceStyle,speed,pass,warm,warmSource,false,"CPU_FASTPATH_V6.45.13");
    }

    /** Finish a previously prepared chunk. Ordered callers keep the CUDA lane serialized. */
    public Result synthesizePrepared(PreparedSynthesis prepared){
        if(prepared==null)throw new IllegalArgumentException("Prepared Kokoro synthesis is null");
        if(closed)throw new IllegalStateException("Kokoro model is closed");
        try{
            return finishPreparedAttempt(prepared);
        }catch(KAIKokoroCudaResidentGraph.CudaFailure cudaFailure){
            if(!prepared.residentGenerator)throw cudaFailure;
            KAIKokoroLog.out("[KAI-KOKORO-CUDA-FALLBACK]","stage=RENDER_BEGIN pass="+prepared.pass+
                    " reason="+cudaFailure.getClass().getSimpleName()+": "+String.valueOf(cudaFailure.getMessage())+
                    " policy=DISCARD_PARTIAL_AND_RESTART_FULL_REQUEST_CPU");
            PreparedSynthesis fallback=prepareAttempt(prepared.phonemes,prepared.voiceStyle,prepared.speed,prepared.pass,prepared.warm,prepared.warmSource,
                    false,"CPU_FALLBACK_AFTER_CUDA_FAILURE_V6.45.13");
            Result result=finishPreparedAttempt(fallback);
            KAIKokoroLog.out("[KAI-KOKORO-CUDA-FALLBACK]","stage=COMPLETE pass="+prepared.pass+
                    " samples="+result.audio().length+" ms="+result.millis()+" backend=CPU_FALLBACK");
            return result;
        }
    }

    private PreparedSynthesis prepareAttempt(String phonemes,float[] voiceStyle,double speed,long pass,boolean warm,String warmSource,
            boolean residentGenerator,String backend){
        try{
            return KAIKokoroMath.withCpuOnly(() -> preparePhonemesAttempt(
                    phonemes,voiceStyle,speed,pass,warm,warmSource,residentGenerator,backend));
        }catch(RuntimeException e){throw e;}
        catch(Exception e){throw new IllegalStateException("Kokoro preparation attempt failed",e);}
    }

    private PreparedSynthesis preparePhonemesAttempt(String phonemes,float[] voiceStyle,double speed,long pass,boolean warm,String warmSource,
            boolean residentGenerator,String backend){
        KAIKokoroProfiler.Stats profile=KAIKokoroProfiler.begin();
        long st=System.nanoTime();
        try{
            int[] ids=cfg.encodePhonemes(phonemes);
            float[] predStyle=Arrays.copyOfRange(voiceStyle,128,256),decStyle=Arrays.copyOfRange(voiceStyle,0,128);
            KAIKokoroLog.out("[KAI-KOKORO]","BEGIN phonemeChars="+(phonemes==null?0:phonemes.codePointCount(0,phonemes.length()))+
                    " tokens="+ids.length+" speed="+speed+" backend="+backend+" pass="+pass+" warm="+warm+
                    " warmSource="+warmSource+" residentGenerator="+residentGenerator+" staged=true");

            long q=System.nanoTime();float[][] bert=residentGenerator?residentCudaGraph.albert(ids):albert(ids);KAIKokoroProfiler.stage("albert",System.nanoTime()-q);
            q=System.nanoTime();float[][] dToken=linear(bert,req(t,"bert_encoder.weight"),req(t,"bert_encoder.bias"));float[][] dEn=transpose(dToken);KAIKokoroProfiler.stage("bertProjection",System.nanoTime()-q);
            q=System.nanoTime();float[][] d=durationEncoder(dEn,predStyle);KAIKokoroProfiler.stage("durationEncoder",System.nanoTime()-q);
            q=System.nanoTime();float[][] durHidden=biLstm(d,t,"predictor.lstm");KAIKokoroProfiler.stage("durationLstm",System.nanoTime()-q);
            q=System.nanoTime();float[][] durLogits=linear(durHidden,req(t,"predictor.duration_proj.linear_layer.weight"),req(t,"predictor.duration_proj.linear_layer.bias"));KAIKokoroProfiler.stage("durationProjection",System.nanoTime()-q);
            int[] durations=new int[ids.length];int frames=0;
            for(int i=0;i<durations.length;i++){double sum=0;for(float v:durLogits[i])sum+=sigmoid(v);int n=(int)Math.round(sum/speed);durations[i]=Math.max(1,n);frames+=durations[i];}
            if(frames>20000)throw new IllegalStateException("Kokoro predicted excessive frame count: "+frames);
            KAIKokoroLog.out("[KAI-KOKORO]","duration tokens="+ids.length+" frames="+frames+" approxAudio="+String.format(java.util.Locale.ROOT,"%.3fs",frames*600.0/SAMPLE_RATE));

            q=System.nanoTime();float[][] en=align(transpose(d),durations,frames);float[][] shared=biLstm(transpose(en),t,"predictor.shared");float[][] sharedC=transpose(shared);KAIKokoroProfiler.stage("sharedProsodyLstm",System.nanoTime()-q);
            q=System.nanoTime();float[] f0=prosodyBranch("predictor.F0", "predictor.F0_proj", sharedC,predStyle);KAIKokoroProfiler.stage("prosodyF0",System.nanoTime()-q);
            q=System.nanoTime();float[] noise=prosodyBranch("predictor.N", "predictor.N_proj", sharedC,predStyle);KAIKokoroProfiler.stage("prosodyNoise",System.nanoTime()-q);

            q=System.nanoTime();float[][] text=textEncoder(ids);KAIKokoroProfiler.stage("textEncoder",System.nanoTime()-q);
            q=System.nanoTime();float[][] asr=align(text,durations,frames);KAIKokoroProfiler.stage("textAlign",System.nanoTime()-q);
            q=System.nanoTime();GeneratorPrepared generator=prepareDecoder(asr,f0,noise,decStyle);KAIKokoroProfiler.stage("decoderPrepare",System.nanoTime()-q);
            long prepareNs=System.nanoTime()-st;
            KAIKokoroProfiler.stage("pipelinePrepare",prepareNs);
            KAIKokoroLog.out("[KAI-KOKORO-PIPELINE]","stage=PREPARED pass="+pass+" tokens="+ids.length+
                    " prepareMs="+(prepareNs/1_000_000L)+" residentGenerator="+residentGenerator+
                    " policy=CPU_MIDPIPE_BEFORE_ORDERED_RENDER");
            return new PreparedSynthesis(phonemes,voiceStyle,speed,pass,warm,warmSource,residentGenerator,backend,ids,durations,generator,profile,prepareNs);
        }catch(Throwable failure){
            KAIKokoroProfiler.end();
            throw failure;
        }finally{
            // The profile object is retained in PreparedSynthesis and reattached by the render thread.
            if(KAIKokoroProfiler.current()==profile)KAIKokoroProfiler.end();
        }
    }

    private Result finishPreparedAttempt(PreparedSynthesis prepared){
        KAIKokoroProfiler.attach(prepared.profile);
        long renderSt=System.nanoTime();
        try{
            float[] audio=KAIKokoroMath.withCpuOnly(() -> renderGenerator(prepared.generator,prepared.residentGenerator));
            for(int i=0;i<audio.length;i++)if(!Float.isFinite(audio[i]))audio[i]=0;
            long renderNs=System.nanoTime()-renderSt;
            long totalComputeNs=prepared.prepareNs+renderNs;
            long ms=totalComputeNs/1_000_000L;
            KAIKokoroProfiler.stage("pipelineRender",renderNs);
            KAIKokoroLog.out("[KAI-KOKORO-PIPELINE]","stage=RENDERED pass="+prepared.pass+
                    " renderMs="+(renderNs/1_000_000L)+" prepareMs="+prepared.prepareMillis()+
                    " computeMs="+ms+" residentGenerator="+prepared.residentGenerator);
            KAIKokoroLog.out("[KAI-KOKORO]","PASS samples="+audio.length+" seconds="+String.format(java.util.Locale.ROOT,"%.3f",audio.length/(double)SAMPLE_RATE)+
                    " total.ms="+ms+" backend="+prepared.backend+" pass="+prepared.pass+" warm="+prepared.warm+" warmSource="+prepared.warmSource+" staged=true");
            KAIKokoroProfiler.print(prepared.profile,totalComputeNs,audio.length/(double)SAMPLE_RATE);
            return new Result(audio,prepared.durations,prepared.phonemes,prepared.tokenIds,ms);
        }catch(RuntimeException e){throw e;}
        catch(Exception e){throw new IllegalStateException("Kokoro staged render failed",e);}
        finally{KAIKokoroProfiler.end();}
    }

    private float[][] albert(int[] ids){
        KAIKokoroTensor ww=req(t,"bert.embeddings.word_embeddings.weight"),pw=req(t,"bert.embeddings.position_embeddings.weight"),tw=req(t,"bert.embeddings.token_type_embeddings.weight");
        int T=ids.length,E=ww.dim(1);float[][]x=new float[T][E];
        for(int i=0;i<T;i++)for(int c=0;c<E;c++)x[i][c]=ww.get2(ids[i],c)+pw.get2(i,c)+tw.get2(0,c);
        x=layerNorm(x,req(t,"bert.embeddings.LayerNorm.weight"),req(t,"bert.embeddings.LayerNorm.bias"),1e-12);
        x=linear(x,req(t,"bert.encoder.embedding_hidden_mapping_in.weight"),req(t,"bert.encoder.embedding_hidden_mapping_in.bias"));
        String p="bert.encoder.albert_layer_groups.0.albert_layers.0";
        for(int layer=0;layer<cfg.bertLayers;layer++){
            float[][] q=linear(x,req(t,p+".attention.query.weight"),req(t,p+".attention.query.bias"));
            float[][] k=linear(x,req(t,p+".attention.key.weight"),req(t,p+".attention.key.bias"));
            float[][] v=linear(x,req(t,p+".attention.value.weight"),req(t,p+".attention.value.bias"));
            float[][] a=selfAttention(q,k,v,cfg.bertHeads);
            a=linear(a,req(t,p+".attention.dense.weight"),req(t,p+".attention.dense.bias"));
            addInPlace(a,x);
            a=layerNorm(a,req(t,p+".attention.LayerNorm.weight"),req(t,p+".attention.LayerNorm.bias"),1e-12);
            float[][] ff=linear(a,req(t,p+".ffn.weight"),req(t,p+".ffn.bias"));
            for(float[]r:ff)for(int i=0;i<r.length;i++)r[i]=geluNew(r[i]);
            ff=linear(ff,req(t,p+".ffn_output.weight"),req(t,p+".ffn_output.bias"));
            addInPlace(ff,a);
            x=layerNorm(ff,req(t,p+".full_layer_layer_norm.weight"),req(t,p+".full_layer_layer_norm.bias"),1e-12);
        }
        return x;
    }

    private static float[][] selfAttention(float[][]q,float[][]k,float[][]v,int heads){
        int T=q.length,C=q[0].length,D=C/heads;float[][]o=new float[T][C];double scale=1/Math.sqrt(D);
        float[]score=new float[T];
        for(int h=0;h<heads;h++){int base=h*D;for(int i=0;i<T;i++){
            float max=-Float.MAX_VALUE;for(int j=0;j<T;j++){double s=0;for(int d=0;d<D;d++)s+=q[i][base+d]*k[j][base+d];float z=(float)(s*scale);score[j]=z;if(z>max)max=z;}
            double den=0;for(int j=0;j<T;j++){score[j]=(float)Math.exp(score[j]-max);den+=score[j];}for(int j=0;j<T;j++)score[j]/=(float)den;
            for(int d=0;d<D;d++){double s=0;for(int j=0;j<T;j++)s+=score[j]*v[j][base+d];o[i][base+d]=(float)s;}
        }}return o;
    }
    private static void addInPlace(float[][]a,float[][]b){for(int i=0;i<a.length;i++)for(int j=0;j<a[i].length;j++)a[i][j]+=b[i][j];}

    private float[][] durationEncoder(float[][]dEn,float[]style){
        float[][]x=concatCols(transpose(dEn),style); // [T,640]
        for(int layer=0;layer<cfg.nLayer;layer++){
            int li=layer*2;x=biLstm(x,t,"predictor.text_encoder.lstms."+li);
            x=adaLayerNorm(t,"predictor.text_encoder.lstms."+(li+1),x,style);
            x=concatCols(x,style);
        }
        return x;
    }
    private float[][] textEncoder(int[]ids){
        KAIKokoroTensor e=req(t,"text_encoder.embedding.weight");float[][]tok=new float[ids.length][e.dim(1)];for(int i=0;i<ids.length;i++)System.arraycopy(e.data(),ids[i]*e.dim(1),tok[i],0,e.dim(1));float[][]x=transpose(tok);
        int pad=(cfg.textEncoderKernelSize-1)/2;
        for(int i=0;i<cfg.nLayer;i++){
            String p="text_encoder.cnn."+i;
            x=conv(t,p+".0",x,1,pad,1,1);
            float[][]tm=transpose(x);tm=layerNorm(tm,req(t,p+".1.gamma"),req(t,p+".1.beta"),1e-5);for(float[]r:tm)for(int z=0;z<r.length;z++)r[z]=leaky(r[z],.2f);x=transpose(tm);
        }
        return transpose(biLstm(transpose(x),t,"text_encoder.lstm"));
    }
    private static float[][] align(float[][]channelsByToken,int[]dur,int frames){float[][]y=new float[channelsByToken.length][frames];int f=0;for(int tok=0;tok<dur.length;tok++)for(int r=0;r<dur[tok];r++,f++)for(int c=0;c<y.length;c++)y[c][f]=channelsByToken[c][tok];return y;}

    private float[] prosodyBranch(String blockPrefix,String projPrefix,float[][]x,float[]style){
        float[][]z=x;for(int i=0;i<3;i++)z=adainRes(blockPrefix+"."+i,z,style);KAIKokoroTensor w=req(t,projPrefix+".weight"),b=req(t,projPrefix+".bias");float[][]y=conv1d(z,w.data(),w.dim(0),w.dim(1),w.dim(2),b.data(),1,0,1,1);return y[0];
    }

    private float[][] adainRes(String p,float[][]x,float[]style){
        // Kokoro checkpoints exist in both modern parametrizations.weight.original{0,1}
        // and legacy torch.nn.utils.weight_norm weight_{g,v} layouts. The actual
        // convolution helper already supports both. Topology detection must do the
        // same or learned shortcuts/upsample pools silently disappear.
        boolean up=KAIKokoroMath.hasWeight(t,p+".pool");
        boolean learned=KAIKokoroMath.hasWeight(t,p+".conv1x1");
        float[][]shortcut=up?nearest2(x):copy(x);
        if(learned) shortcut=conv(t,p+".conv1x1",shortcut,1,0,1,1);
        float[][]r=adain(t,p+".norm1",x,style);
        r=leaky(r,.2f);
        if(up) r=convT(t,p+".pool",r,2,1,1,1,r.length);
        r=conv(t,p+".conv1",r,1,1,1,1);
        r=adain(t,p+".norm2",r,style);
        r=leaky(r,.2f);
        r=conv(t,p+".conv2",r,1,1,1,1);
        if(r.length!=shortcut.length){
            throw new IllegalStateException("Kokoro AdaIN residual channel mismatch at "+p
                    +": residual="+r.length+" shortcut="+shortcut.length
                    +" input="+x.length+" up="+up+" learned="+learned);
        }
        int n=Math.min(r[0].length,shortcut[0].length);
        r=cropTime(r,n);shortcut=cropTime(shortcut,n);
        return add(r,shortcut,RSQRT2);
    }
    private static float[][]copy(float[][]x){float[][]y=new float[x.length][];for(int i=0;i<x.length;i++)y[i]=x[i].clone();return y;}

    private GeneratorPrepared prepareDecoder(float[][]asr,float[]f0curve,float[]noise,float[]style){
        float[][]f0=conv(t,"decoder.F0_conv",new float[][]{f0curve},2,1,1,1);
        float[][]nn=conv(t,"decoder.N_conv",new float[][]{noise},2,1,1,1);
        int base=Math.min(asr[0].length,Math.min(f0[0].length,nn[0].length));
        asr=cropTime(asr,base);f0=cropTime(f0,base);nn=cropTime(nn,base);
        float[][]x=adainRes("decoder.encode",concatChannels(asr,f0,nn),style);
        KAIKokoroProfiler.signal("decoder.encode",x);
        float[][]asrRes=conv(t,"decoder.asr_res.0",asr,1,0,1,1);
        boolean res=true;
        for(int i=0;i<4;i++){
            if(res){
                int n=Math.min(x[0].length,Math.min(asrRes[0].length,Math.min(f0[0].length,nn[0].length)));
                x=concatChannels(cropTime(x,n),cropTime(asrRes,n),cropTime(f0,n),cropTime(nn,n));
            }
            x=adainRes("decoder.decode."+i,x,style);
            KAIKokoroProfiler.signal("decoder.decode."+i,x);
            if(i==3)res=false;
        }
        return prepareGeneratorInput(x,style,f0curve);
    }

    /** CPU-side source/STFT preparation moved ahead of the ordered CUDA render lane. */
    private GeneratorPrepared prepareGeneratorInput(float[][]x,float[]style,float[]f0){
        KAIKokoroProfiler.signal("generator.input",x);
        int upScale=1;for(int u:cfg.upsampleRates)upScale*=u;int sampleScale=upScale*cfg.istftHop;
        long q=System.nanoTime();
        float[]f0sample=nearest1d(f0,sampleScale);
        float[]harmonic=harmonicSource(f0sample,sampleScale);
        KAIKokoroProfiler.stage("generator.source",System.nanoTime()-q);
        KAIKokoroProfiler.signal("generator.source",harmonic);
        q=System.nanoTime();
        Spectrogram hs=stft(harmonic,cfg.istftNfft,cfg.istftHop);
        KAIKokoroProfiler.stage("generator.sourceStft",System.nanoTime()-q);
        float[][]har=new float[(cfg.istftNfft/2+1)*2][hs.mag[0].length];
        for(int c=0;c<hs.mag.length;c++){har[c]=hs.mag[c];har[c+hs.mag.length]=hs.phase[c];}
        return new GeneratorPrepared(x,style.clone(),har);
    }

    private float[] renderGenerator(GeneratorPrepared prepared,boolean residentGenerator){
        long generatorSt=System.nanoTime();
        float[][]x=prepared.x();
        float[]style=prepared.style();
        float[][]har=prepared.harmonicSpectral();
        long q;
        if(residentGenerator){
            q=System.nanoTime();
            KAIKokoroCudaResidentGraph.Spectral spectral=residentCudaGraph.generator(x,style,har);
            KAIKokoroProfiler.stage("generator.cudaResident",System.nanoTime()-q);
            KAIKokoroProfiler.signal("generator.magnitude",spectral.magnitude());
            KAIKokoroProfiler.signal("generator.phase",spectral.phase());
            q=System.nanoTime();
            float[]audio=istft(spectral.magnitude(),spectral.phase(),cfg.istftNfft,cfg.istftHop);
            KAIKokoroProfiler.stage("generator.istft",System.nanoTime()-q);
            KAIKokoroProfiler.signal("generator.audioAfterIstft",audio);
            KAIKokoroProfiler.stage("generator.total",System.nanoTime()-generatorSt);
            return audio;
        }
        int resIndex=0;
        for(int i=0;i<cfg.upsampleRates.length;i++){
            x=leaky(x,.1f);
            int strideF0=1;for(int z=i+1;z<cfg.upsampleRates.length;z++)strideF0*=cfg.upsampleRates[z];
            q=System.nanoTime();
            KAIKokoroTensor nw=req(t,"decoder.generator.noise_convs."+i+".weight"),nb=req(t,"decoder.generator.noise_convs."+i+".bias");
            int kernel=nw.dim(2),pad=i+1<cfg.upsampleRates.length?(strideF0+1)/2:0;
            float[][]xs=conv1d(har,nw.data(),nw.dim(0),nw.dim(1),kernel,nb.data(),Math.max(1,strideF0),pad,1,1);
            KAIKokoroProfiler.stage("generator.noiseConv."+i,System.nanoTime()-q);
            q=System.nanoTime();xs=genAdaBlock("decoder.generator.noise_res."+i,xs,style);KAIKokoroProfiler.stage("generator.noiseRes."+i,System.nanoTime()-q);KAIKokoroProfiler.signal("generator.noiseRes."+i,xs);
            int k=cfg.upsampleKernelSizes[i],u=cfg.upsampleRates[i];q=System.nanoTime();x=convT(t,"decoder.generator.ups."+i,x,u,(k-u)/2,0,1,1);KAIKokoroProfiler.stage("generator.upsample."+i,System.nanoTime()-q);KAIKokoroProfiler.signal("generator.upsample."+i,x);
            if(i==cfg.upsampleRates.length-1)x=reflectionPadLeft(x,1);
            int n=Math.min(x[0].length,xs[0].length);x=cropTime(x,n);xs=cropTime(xs,n);for(int c=0;c<x.length;c++)for(int z=0;z<n;z++)x[c][z]+=xs[c][z];KAIKokoroProfiler.signal("generator.sourceAdd."+i,x);
            q=System.nanoTime();float[][]sum=null;for(int j=0;j<cfg.resblockKernelSizes.length;j++){float[][]r=genAdaBlock("decoder.generator.resblocks."+(resIndex++),x,style);if(sum==null)sum=r;else{int m=Math.min(sum[0].length,r[0].length);sum=cropTime(sum,m);r=cropTime(r,m);for(int c=0;c<sum.length;c++)for(int z=0;z<m;z++)sum[c][z]+=r[c][z];}}for(int c=0;c<sum.length;c++)for(int z=0;z<sum[c].length;z++)sum[c][z]/=cfg.resblockKernelSizes.length;x=sum;KAIKokoroProfiler.stage("generator.resblocks."+i,System.nanoTime()-q);KAIKokoroProfiler.signal("generator.resblocks."+i,x);
        }
        q=System.nanoTime();x=leaky(x,.01f);KAIKokoroProfiler.signal("generator.postActivationSlope001",x);
        x=conv(t,"decoder.generator.conv_post",x,1,3,1,1);KAIKokoroProfiler.stage("generator.convPost",System.nanoTime()-q);KAIKokoroProfiler.signal("generator.convPost",x);
        int bins=cfg.istftNfft/2+1;float[][]mag=new float[bins][x[0].length],phase=new float[bins][x[0].length];for(int c=0;c<bins;c++)for(int z=0;z<x[c].length;z++){mag[c][z]=(float)Math.exp(x[c][z]);phase[c][z]=(float)Math.sin(x[bins+c][z]);}
        KAIKokoroProfiler.signal("generator.magnitude",mag);KAIKokoroProfiler.signal("generator.phase",phase);
        q=System.nanoTime();float[]audio=istft(mag,phase,cfg.istftNfft,cfg.istftHop);KAIKokoroProfiler.stage("generator.istft",System.nanoTime()-q);KAIKokoroProfiler.signal("generator.audioAfterIstft",audio);
        KAIKokoroProfiler.stage("generator.total",System.nanoTime()-generatorSt);
        return audio;
    }

    private float[][] genAdaBlock(String p,float[][]x,float[]style){float[][]z=x;for(int i=0;i<3;i++){float[][]r=adain(t,p+".adain1."+i,z,style);float[]a1=req(t,p+".alpha1."+i).data();r=snake(r,a1);KAIKokoroTensor v1=weightTensor(t,p+".convs1."+i);int k=v1.dim(2),d=(k==3?new int[]{1,3,5}[i]:new int[]{1,3,5}[i]);r=conv(t,p+".convs1."+i,r,1,(k*d-d)/2,d,1);r=adain(t,p+".adain2."+i,r,style);r=snake(r,req(t,p+".alpha2."+i).data());r=conv(t,p+".convs2."+i,r,1,(k-1)/2,1,1);int n=Math.min(z[0].length,r[0].length);z=cropTime(z,n);r=cropTime(r,n);for(int c=0;c<z.length;c++)for(int q=0;q<n;q++)z[c][q]+=r[c][q];}return z;}

    /**
     * Port of Kokoro/ISTFTNet SineGen + SourceModuleHnNSF.
     *
     * The old V6.32.0 source advanced every harmonic directly at 24 kHz. That
     * is not what Kokoro's reference SineGen does: it converts the sample-rate
     * F0 to fractional radians, downsamples those increments back to the
     * predictor-rate grid, cumulatively integrates phase there, then linearly
     * interpolates the integrated phase to sample rate. Keeping this topology is
     * important because it avoids staircase-F0 phase discontinuities that sound
     * buzzy/metallic.
     */
    private float[] harmonicSource(float[]f0,int upsampleScale){
        if(Boolean.getBoolean("kai.kokoro.source.legacy")) return harmonicSourceLegacy(f0);
        final int harmonics=9;
        final int n=f0.length;
        if(n==0)return new float[0];
        final int scale=Math.max(1,upsampleScale);
        final long seed=Long.getLong("kai.kokoro.source.seed",0x4b4f4b4f524fL);
        final Random rnd=new Random(seed);

        // rad_values = (f0 * [1..9] / sampling_rate) % 1
        float[][]rad=new float[n][harmonics];
        for(int i=0;i<n;i++){
            double base=Math.max(0.0,f0[i])/SAMPLE_RATE;
            for(int h=0;h<harmonics;h++){
                double r=(base*(h+1))%1.0;
                rad[i][h]=(float)r;
            }
        }
        // Reference SineGen injects uniform initial phase on overtones only.
        for(int h=1;h<harmonics;h++)rad[0][h]+=rnd.nextFloat();

        // F.interpolate(..., scale_factor=1/upsample_scale, mode="linear")
        int lowLen=Math.max(1,n/scale);
        float[][]low=linearInterpolateTime(rad,lowLen);

        // phase = cumsum(rad_values) * 2*pi, then phase *= upsample_scale
        // before the final linear interpolation back to sample rate.
        float[][]phaseLow=new float[lowLen][harmonics];
        double[]acc=new double[harmonics];
        for(int i=0;i<lowLen;i++)for(int h=0;h<harmonics;h++){
            acc[h]+=low[i][h];
            phaseLow[i][h]=(float)(acc[h]*(2.0*Math.PI)*scale);
        }
        float[][]phase=linearInterpolateTime(phaseLow,n);

        float[][]sines=new float[n][harmonics];
        long voicedCount=0;
        double sourceSq=0;
        float sourcePeak=0;
        for(int i=0;i<n;i++){
            boolean voiced=f0[i]>10f;
            if(voiced)voicedCount++;
            double noiseAmp=voiced?0.003:(0.1/3.0);
            for(int h=0;h<harmonics;h++){
                double sine=0.1*Math.sin(phase[i][h]);
                double value=(voiced?sine:0.0)+rnd.nextGaussian()*noiseAmp;
                sines[i][h]=(float)value;
            }
        }
        float[][]merged=linear(sines,req(t,"decoder.generator.m_source.l_linear.weight"),req(t,"decoder.generator.m_source.l_linear.bias"));
        float[]o=new float[n];
        for(int i=0;i<n;i++){
            o[i]=(float)Math.tanh(merged[i][0]);
            float a=Math.abs(o[i]);if(a>sourcePeak)sourcePeak=a;sourceSq+=(double)o[i]*o[i];
        }
        KAIKokoroLog.out("[KAI-KOKORO-SOURCE]","mode=ISTFTNET_SINEGEN_TOPOLOGY_PARITY_V6.32.0 samples="+n+
                " upsampleScale="+scale+" predictorSamples="+lowLen+
                " voicedPct="+String.format(java.util.Locale.ROOT,"%.2f",100.0*voicedCount/n)+
                " peak="+String.format(java.util.Locale.ROOT,"%.6f",sourcePeak)+
                " rms="+String.format(java.util.Locale.ROOT,"%.6f",Math.sqrt(sourceSq/n))+
                " seed="+seed);
        return o;
    }

    /** V6.32.0 source retained only as an explicit A/B diagnostic fallback. */
    private float[] harmonicSourceLegacy(float[]f0){
        int n=f0.length;float[][]sines=new float[n][9];double[]phase=new double[9];Random rnd=new Random(0x4b4f4b4f524fL);
        for(int i=0;i<n;i++){boolean voiced=f0[i]>10;for(int h=0;h<9;h++){phase[h]+=2*Math.PI*(h+1)*Math.max(0,f0[i])/SAMPLE_RATE;phase[h]%=2*Math.PI;double noise=rnd.nextGaussian()*(voiced?.003:.1/3);sines[i][h]=(float)((voiced?.1*Math.sin(phase[h]):0)+noise);}}
        float[][]merged=linear(sines,req(t,"decoder.generator.m_source.l_linear.weight"),req(t,"decoder.generator.m_source.l_linear.bias"));float[]o=new float[n];for(int i=0;i<n;i++)o[i]=(float)Math.tanh(merged[i][0]);
        KAIKokoroLog.out("[KAI-KOKORO-SOURCE]","mode=LEGACY_V6.32.0 samples="+n);
        return o;
    }

    /** PyTorch F.interpolate 1-D linear geometry with align_corners=false. */
    static float[][] linearInterpolateTime(float[][]x,int outLen){
        int inLen=x.length;if(inLen==0||outLen<=0)return new float[0][0];
        int channels=x[0].length;float[][]y=new float[outLen][channels];
        if(inLen==1){for(int o=0;o<outLen;o++)System.arraycopy(x[0],0,y[o],0,channels);return y;}
        double scale=inLen/(double)outLen;
        for(int o=0;o<outLen;o++){
            double src=(o+0.5)*scale-0.5;
            if(src<0)src=0;if(src>inLen-1)src=inLen-1;
            int i0=(int)Math.floor(src),i1=Math.min(inLen-1,i0+1);float w=(float)(src-i0);
            for(int c=0;c<channels;c++)y[o][c]=x[i0][c]+(x[i1][c]-x[i0][c])*w;
        }
        return y;
    }
    private static float[] nearest1d(float[]x,int scale){float[]y=new float[x.length*scale];for(int i=0;i<x.length;i++)Arrays.fill(y,i*scale,(i+1)*scale,x[i]);return y;}
    private static float[][]reflectionPadLeft(float[][]x,int n){float[][]y=new float[x.length][x[0].length+n];for(int c=0;c<x.length;c++){for(int i=0;i<n;i++)y[c][i]=x[c][Math.min(x[c].length-1,n-i)];System.arraycopy(x[c],0,y[c],n,x[c].length);}return y;}

    private record Spectrogram(float[][]mag,float[][]phase){}
    static float[] stftRoundTripForTest(float[]x,int nfft,int hop){Spectrogram s=stft(x,nfft,hop);return istft(s.mag,s.phase,nfft,hop);}
    private static Spectrogram stft(float[]x,int nfft,int hop){long pst=System.nanoTime();int pad=nfft/2;float[]xp=reflectPad(x,pad);int frames=1+(xp.length-nfft)/hop,bins=nfft/2+1;float[][]m=new float[bins][frames],p=new float[bins][frames];double[]win=hann(nfft);for(int f=0;f<frames;f++){int st=f*hop;for(int k=0;k<bins;k++){double re=0,im=0;for(int n=0;n<nfft;n++){double a=-2*Math.PI*k*n/nfft,v=xp[st+n]*win[n];re+=v*Math.cos(a);im+=v*Math.sin(a);}m[k][f]=(float)Math.hypot(re,im);p[k][f]=(float)Math.atan2(im,re);}}KAIKokoroProfiler.op("stft",System.nanoTime()-pst);return new Spectrogram(m,p);}
    private static float[] istft(float[][]mag,float[][]phase,int nfft,int hop){long pst=System.nanoTime();int bins=nfft/2+1,frames=mag[0].length;int padded=(frames-1)*hop+nfft;double[]y=new double[padded],den=new double[padded],win=hann(nfft);for(int f=0;f<frames;f++){double[]re=new double[nfft],im=new double[nfft];for(int k=0;k<bins;k++){re[k]=mag[k][f]*Math.cos(phase[k][f]);im[k]=mag[k][f]*Math.sin(phase[k][f]);if(k>0&&k<nfft/2){re[nfft-k]=re[k];im[nfft-k]=-im[k];}}for(int n=0;n<nfft;n++){double v=0;for(int k=0;k<nfft;k++){double a=2*Math.PI*k*n/nfft;v+=re[k]*Math.cos(a)-im[k]*Math.sin(a);}v/=nfft;int pos=f*hop+n;y[pos]+=v*win[n];den[pos]+=win[n]*win[n];}}int trim=nfft/2,len=Math.max(0,padded-2*trim);float[]o=new float[len];for(int i=0;i<len;i++){int q=i+trim;o[i]=(float)(den[q]>1e-10?y[q]/den[q]:0);}KAIKokoroProfiler.op("istft",System.nanoTime()-pst);return o;}
    private static double[]hann(int n){double[]w=new double[n];for(int i=0;i<n;i++)w[i]=0.5-0.5*Math.cos(2*Math.PI*i/n);return w;}
    private static float[]reflectPad(float[]x,int p){float[]y=new float[x.length+2*p];for(int i=0;i<p;i++)y[i]=x[Math.min(x.length-1,p-i)];System.arraycopy(x,0,y,p,x.length);for(int i=0;i<p;i++)y[p+x.length+i]=x[Math.max(0,x.length-2-i)];return y;}
    @Override public synchronized void close(){
        if(closed)return;
        Map<String,KAIKokoroTensor> tensors=t;
        long cudaBefore=residentCudaGraph.residentBytes();
        long weightNormBefore=tensors==null?0L:KAIKokoroMath.effectiveWeightCacheBytes(tensors);
        try{
            residentCudaGraph.close();
        }finally{
            try{if(tensors!=null)KAIKokoroMath.clearEffectiveWeightCache(tensors);}
            finally{KAIKokoroMath.resetCudaState();}
        }
        long weightNormAfter=tensors==null?0L:KAIKokoroMath.effectiveWeightCacheBytes(tensors);
        long cudaAfter=residentCudaGraph.residentBytes();
        t=null;
        closed=true;
        boolean cudaClosed=residentCudaGraph.closed();
        boolean hostRefsReleased=residentCudaGraph.hostReferencesReleased()&&t==null;
        boolean legacyCudaReleased=KAIKokoroMath.cudaStateReleased();
        cleanupSnapshot=new CleanupSnapshot(true,cudaClosed,legacyCudaReleased,hostRefsReleased,weightNormAfter,cudaAfter);
        KAIKokoroLog.out("[KAI-KOKORO-RELEASE-CERT]","stage=MODEL_CLOSE modelClosed=true cudaSessionClosed="+cudaClosed+
                " legacyCudaStateReleased="+legacyCudaReleased+
                " hostReferencesReleased="+hostRefsReleased+
                " weightNormCacheBytesBefore="+weightNormBefore+" weightNormCacheBytesAfter="+weightNormAfter+
                " cudaResidentBytesBefore="+cudaBefore+" cudaResidentBytesAfter="+cudaAfter);
        KAIKokoroLog.out("[KAI-KOKORO-RESIDENCY]","stage=MODEL_RESOURCES_CLOSED hostResidentEstimateBytes="+hostResidentBytesEstimate()+" weightNormCacheBytes="+weightNormCacheBytes);
    }

}
