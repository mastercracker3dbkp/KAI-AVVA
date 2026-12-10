package cl.mc3d.kai.whisper;

/**
 * Correctness-first OpenAI Whisper audio encoder over lazy legacy-GGML tensors.
 * Heavy linear projections route through the projection engine. V6.32.0 also
 * routes standard Whisper MHA through CUDA when the projection backend exposes
 * a shared CUDA context, with exact CPU fallback.
 */
public final class KAIWhisperEncoderReference {
    private static final float LN_EPS=1.0e-5f;
    private KAIWhisperEncoderReference() {}

    /** Historical full 30 s CPU-reference path. */
    public static float[][] encode(KAIWhisperModel model,float[][] logMel) {
        try(KAIWhisperProjectionEngine engine=new KAIWhisperCpuProjectionEngine()) {
            return encode(model,logMel,model.hparams.nAudioCtx,engine,true);
        }
    }

    /** Historical bounded full-context certification path. */
    public static float[][] encode(KAIWhisperModel model,float[][] logMel,int maxEncodedFrames) {
        try(KAIWhisperProjectionEngine engine=new KAIWhisperCpuProjectionEngine()) {
            return encode(model,logMel,maxEncodedFrames,engine,true);
        }
    }

    /**
     * Runtime path. When padToFullContext=false only real Mel frames are encoded;
     * this is compatible with whisper.cpp's reduced/experimental audio context
     * and is essential for interactive short-recording certification.
     */
    public static float[][] encode(KAIWhisperModel model,float[][] logMel,int maxEncodedFrames,
                                   KAIWhisperProjectionEngine engine,boolean padToFullContext) {
        return encode(model,logMel,maxEncodedFrames,engine,padToFullContext,null);
    }

    /** Runtime path with optional UI/progress callback. */
    public static float[][] encode(KAIWhisperModel model,float[][] logMel,int maxEncodedFrames,
                                   KAIWhisperProjectionEngine engine,boolean padToFullContext,
                                   java.util.function.Consumer<String> progress) {
        int nMels=model.hparams.nMels;
        if(logMel.length!=nMels) throw new IllegalArgumentException("Mel rows="+logMel.length+" model="+nMels);
        int inputFrames=logMel.length==0?0:logMel[0].length;
        if(inputFrames<=0) throw new IllegalArgumentException("empty Whisper Mel frames");
        int rawFrames=padToFullContext?model.hparams.nAudioCtx*2:Math.min(inputFrames,model.hparams.nAudioCtx*2);
        float[][] mel=new float[nMels][rawFrames];
        for(int m=0;m<nMels;m++) {
            if(logMel[m].length!=inputFrames) throw new IllegalArgumentException("ragged Mel");
            System.arraycopy(logMel[m],0,mel[m],0,Math.min(rawFrames,inputFrames));
        }

        KAIWhisperTensor conv1w=model.tensor("encoder.conv1.weight");
        KAIWhisperTensor conv1b=model.tensor("encoder.conv1.bias");
        KAIWhisperTensor conv2w=model.tensor("encoder.conv2.weight");
        KAIWhisperTensor conv2b=model.tensor("encoder.conv2.bias");
        float[][] x=KAIWhisperConv1D.forward(mel,KAIWhisperGGMLMath.convWeight(conv1w),conv1b.readAllF32(),1,1);
        KAIWhisperConv1D.geluInPlace(x);
        x=KAIWhisperConv1D.forward(x,KAIWhisperGGMLMath.convWeight(conv2w),conv2b.readAllF32(),2,1);
        KAIWhisperConv1D.geluInPlace(x);

        int state=model.hparams.nAudioState;
        int frames=Math.min(Math.min(x.length==0?0:x[0].length,model.hparams.nAudioCtx),Math.max(1,maxEncodedFrames));
        float[][] seq=new float[frames][state];
        for(int t=0;t<frames;t++) for(int c=0;c<state;c++) seq[t][c]=x[c][t];
        float[] pos=model.tensor("encoder.positional_embedding").readAllF32();
        if(pos.length<(long)model.hparams.nAudioCtx*state) throw new IllegalArgumentException("encoder positional embedding size");
        for(int t=0;t<frames;t++) for(int c=0;c<state;c++) seq[t][c]+=pos[t*state+c];

        try(KAIWhisperAttention.Session attention=KAIWhisperAttention.open(engine,
                model.hparams.nAudioLayer,model.hparams.nAudioCtx,state,model.hparams.nAudioHead)) {
            for(int layer=0;layer<model.hparams.nAudioLayer;layer++) {
                long t0=System.nanoTime();
                seq=block(model,seq,layer,engine,attention);
                double layerMs=(System.nanoTime()-t0)/1e6;
                System.out.printf(java.util.Locale.ROOT,
                        "[KAI-WHISPER-ENCODER] layer=%d/%d frames=%d state=%d ms=%.3f backend=%s attention=%s%n",
                        layer+1,model.hparams.nAudioLayer,frames,state,layerMs,engine.backend(),attention.backend());
                if(progress!=null) progress.accept(String.format(java.util.Locale.ROOT,
                        "Encoder %d/%d · %.1f ms",layer+1,model.hparams.nAudioLayer,layerMs));
            }
            System.out.println("[KAI-WHISPER-CUDA-ATTN] encoder.metrics "+attention.metrics());
        }
        return KAIWhisperTensorMath.layerNorm(seq,
                model.tensor("encoder.ln_post.weight").readAllF32(),
                model.tensor("encoder.ln_post.bias").readAllF32(),LN_EPS);
    }

    private static float[][] block(KAIWhisperModel m,float[][] x,int layer,KAIWhisperProjectionEngine engine,
                                   KAIWhisperAttention.Session attention) {
        String p="encoder.blocks."+layer+".";
        float[][] n1=KAIWhisperTensorMath.layerNorm(x,vec(m,p+"attn_ln.weight"),vec(m,p+"attn_ln.bias"),LN_EPS);
        float[][] q=lin(m,engine,n1,p+"attn.query.weight",p+"attn.query.bias");
        float[][] k=lin(m,engine,n1,p+"attn.key.weight",p+"attn.key.bias");
        float[][] v=lin(m,engine,n1,p+"attn.value.weight",p+"attn.value.bias");
        float[][] a=attention.encoder(q,k,v);
        a=lin(m,engine,a,p+"attn.out.weight",p+"attn.out.bias");
        KAIWhisperTensorMath.addInPlace(x,a);

        float[][] n2=KAIWhisperTensorMath.layerNorm(x,vec(m,p+"mlp_ln.weight"),vec(m,p+"mlp_ln.bias"),LN_EPS);
        float[][] ff=lin(m,engine,n2,p+"mlp.0.weight",p+"mlp.0.bias");
        KAIWhisperTensorMath.geluInPlace(ff);
        ff=lin(m,engine,ff,p+"mlp.2.weight",p+"mlp.2.bias");
        KAIWhisperTensorMath.addInPlace(x,ff);
        return x;
    }

    private static float[][] lin(KAIWhisperModel m,KAIWhisperProjectionEngine e,float[][] x,String w,String b) {
        return e.linear(x,m.tensor(w),m.tensorOrNull(b));
    }
    private static float[] vec(KAIWhisperModel m,String name) { return m.tensor(name).readAllF32(); }
}
