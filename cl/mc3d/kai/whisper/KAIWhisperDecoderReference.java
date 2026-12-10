package cl.mc3d.kai.whisper;

import java.util.Locale;

/**
 * Autoregressive Whisper decoder with exact self KV-cache and precomputed
 * cross-attention K/V. Heavy projections are delegated to the selected engine.
 */
public final class KAIWhisperDecoderReference implements AutoCloseable {
    private static final float LN_EPS=1.0e-5f;
    private final KAIWhisperModel model;
    private final KAIWhisperProjectionEngine engine;
    private final int layers,state,heads,textCtx;
    private final float[][][] crossK,crossV;
    private final KAIWhisperAttention.Session attention;
    private float[][][] selfK,selfV;

    public KAIWhisperDecoderReference(KAIWhisperModel model,float[][] encoded,
                                      KAIWhisperProjectionEngine engine) {
        this(model,encoded,engine,null);
    }

    public KAIWhisperDecoderReference(KAIWhisperModel model,float[][] encoded,
                                      KAIWhisperProjectionEngine engine,
                                      java.util.function.Consumer<String> progress) {
        this.model=model; this.engine=engine;
        this.layers=model.hparams.nTextLayer; this.state=model.hparams.nTextState;
        this.heads=model.hparams.nTextHead; this.textCtx=model.hparams.nTextCtx;
        if(encoded.length==0 || encoded[0].length!=state) throw new IllegalArgumentException("encoded audio shape");
        attention=KAIWhisperAttention.open(engine,layers,textCtx,state,heads);
        crossK=new float[layers][][]; crossV=new float[layers][][];
        for(int l=0;l<layers;l++) {
            long t0=System.nanoTime();
            String p="decoder.blocks."+l+".cross_attn.";
            crossK[l]=engine.linear(encoded,model.tensor(p+"key.weight"),model.tensorOrNull(p+"key.bias"));
            crossV[l]=engine.linear(encoded,model.tensor(p+"value.weight"),model.tensorOrNull(p+"value.bias"));
            attention.prepareCross(l,crossK[l],crossV[l]);
            double layerMs=(System.nanoTime()-t0)/1e6;
            System.out.printf(Locale.ROOT,"[KAI-WHISPER-CROSSKV] layer=%d/%d audioFrames=%d ms=%.3f backend=%s%n",
                    l+1,layers,encoded.length,layerMs,engine.backend());
            if(progress!=null) progress.accept(String.format(Locale.ROOT,
                    "Cross-KV %d/%d · %.1f ms",l+1,layers,layerMs));
        }
        resetSelfCache();
    }

    public void resetSelfCache() {
        selfK=new float[layers][textCtx][];
        selfV=new float[layers][textCtx][];
        attention.resetSelfCache();
    }

    /** Processes one token at absolute decoder position and returns next-token logits when requested. */
    public float[] forwardToken(int token,int position,boolean produceLogits) {
        if(position<0 || position>=textCtx) throw new IllegalArgumentException("Whisper text context exhausted: "+position);
        float[] x=new float[state];
        model.tensor("decoder.token_embedding.weight").readRowF32(token,x);
        float[] pe=new float[state];
        model.tensor("decoder.positional_embedding").readRowF32(position,pe);
        addInPlace(x,pe);

        for(int l=0;l<layers;l++) {
            String p="decoder.blocks."+l+".";
            float[] n1=layerNorm(x,vec(p+"attn_ln.weight"),vec(p+"attn_ln.bias"));
            float[] q=lin(n1,p+"attn.query.weight",p+"attn.query.bias");
            float[] k=lin(n1,p+"attn.key.weight",p+"attn.key.bias");
            float[] v=lin(n1,p+"attn.value.weight",p+"attn.value.bias");
            selfK[l][position]=k; selfV[l][position]=v;
            float[] a=attention.self(l,q,k,v,position,selfK[l],selfV[l]);
            a=lin(a,p+"attn.out.weight",p+"attn.out.bias");
            addInPlace(x,a);

            float[] nc=layerNorm(x,vec(p+"cross_attn_ln.weight"),vec(p+"cross_attn_ln.bias"));
            float[] cq=lin(nc,p+"cross_attn.query.weight",p+"cross_attn.query.bias");
            float[] ca=attention.cross(l,cq,crossK[l],crossV[l]);
            ca=lin(ca,p+"cross_attn.out.weight",p+"cross_attn.out.bias");
            addInPlace(x,ca);

            float[] nf=layerNorm(x,vec(p+"mlp_ln.weight"),vec(p+"mlp_ln.bias"));
            float[] ff=lin(nf,p+"mlp.0.weight",p+"mlp.0.bias");
            for(int i=0;i<ff.length;i++) ff[i]=KAIWhisperTensorMath.gelu(ff[i]);
            ff=lin(ff,p+"mlp.2.weight",p+"mlp.2.bias");
            addInPlace(x,ff);
        }
        if(!produceLogits) return null;
        x=layerNorm(x,model.tensor("decoder.ln.weight").readAllF32(),model.tensor("decoder.ln.bias").readAllF32());
        return engine.linear(x,model.tensor("decoder.token_embedding.weight"),null);
    }


    public String attentionBackend() { return attention.backend(); }
    public String attentionMetrics() { return attention.metrics(); }
    @Override public void close() { attention.close(); }

    private float[] lin(float[] x,String w,String b) { return engine.linear(x,model.tensor(w),model.tensorOrNull(b)); }
    private float[] vec(String name) { KAIWhisperTensor t=model.tensorOrNull(name); return t==null?null:t.readAllF32(); }

    private static float[] layerNorm(float[] x,float[] weight,float[] bias) {
        int n=x.length; double mean=0.0;
        for(float v:x) mean+=v; mean/=n;
        double var=0.0; for(float v:x){double d=v-mean;var+=d*d;} var/=n;
        double inv=1.0/Math.sqrt(var+LN_EPS);
        float[] y=new float[n];
        for(int i=0;i<n;i++) { double v=(x[i]-mean)*inv; if(weight!=null)v*=weight[i]; if(bias!=null)v+=bias[i]; y[i]=(float)v; }
        return y;
    }
    private static void addInPlace(float[] a,float[] b) { for(int i=0;i<a.length;i++) a[i]+=b[i]; }
}
