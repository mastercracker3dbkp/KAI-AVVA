package cl.mc3d.kai.whisper;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;
import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32Primitives;
import java.util.Locale;
import java.util.stream.IntStream;

/**
 * Whisper multi-head attention. V6.32.0 adds a CUDA-first runtime for encoder
 * bidirectional MHA and decoder self/cross MHA while retaining the exact CPU
 * implementation as permanent failover.
 */
public final class KAIWhisperAttention {
    private KAIWhisperAttention() {}

    /** Historical/reference CPU path. q:[qCtx][state], k/v:[kvCtx][state]. */
    public static float[][] attend(float[][] q, float[][] k, float[][] v,
                                   int heads, boolean causal) {
        int qCtx=q.length, kvCtx=k.length;
        if(kvCtx!=v.length) throw new IllegalArgumentException("K/V ctx");
        if(qCtx==0) return new float[0][0];
        int state=q[0].length;
        if(state%heads!=0) throw new IllegalArgumentException("state/head");
        float[][] out=new float[qCtx][state];
        if(qCtx>=16 && kvCtx>=16) {
            IntStream.range(0,qCtx).parallel().forEach(qi ->
                    attendQuery(q[qi],k,v,kvCtx,heads,causal?qi+1:kvCtx,out[qi]));
        } else {
            for(int qi=0;qi<qCtx;qi++)
                attendQuery(q[qi],k,v,kvCtx,heads,causal?qi+1:kvCtx,out[qi]);
        }
        return out;
    }

    /** Historical/reference CPU path for autoregressive decoder KV caches. */
    public static float[] attendOne(float[] q, float[][] k, float[][] v,
                                    int validKv, int heads) {
        if(validKv<=0 || validKv>k.length || validKv>v.length) throw new IllegalArgumentException("validKv");
        float[] out=new float[q.length];
        attendQuery(q,k,v,validKv,heads,validKv,out);
        return out;
    }

    /** Opens a CUDA-first attention session sharing the projection engine context. */
    public static Session open(KAIWhisperProjectionEngine projection,int layers,int capacity,int state,int heads) {
        return new Session(projection,layers,capacity,state,heads);
    }

    public static final class Session implements AutoCloseable {
        private PhoenixCudaF32Primitives cuda;
        private final int layers, capacity, state, heads, headDim;
        private final SelfState[] self;
        private final CrossState[] cross;
        private Throwable gpuFailure;
        private long encoderCalls, selfCalls, crossCalls, gpuNanos;
        private boolean closed;

        private Session(KAIWhisperProjectionEngine projection,int layers,int capacity,int state,int heads) {
            if(layers<=0||capacity<=0||state<=0||heads<=0||state%heads!=0)
                throw new IllegalArgumentException("Whisper attention session geometry");
            this.layers=layers; this.capacity=capacity; this.state=state; this.heads=heads; this.headDim=state/heads;
            this.self=new SelfState[layers]; this.cross=new CrossState[layers];
            boolean requested=Boolean.parseBoolean(System.getProperty("kai.whisper.cudaAttention","true"));
            PhoenixCudaF32MatVec peer=requested && projection!=null?projection.cudaPeerOrNull():null;
            if(!requested) System.out.println("[KAI-WHISPER-CUDA-ATTN] disabled by -Dkai.whisper.cudaAttention=false");
            if(peer!=null) {
                try {
                    cuda=PhoenixCudaF32Primitives.openShared(peer);
                    System.out.printf(Locale.ROOT,
                            "[KAI-WHISPER-CUDA-ATTN] READY layers=%d capacity=%d state=%d heads=%d headDim=%d context=SHARED_MATVEC%n",
                            layers,capacity,state,heads,headDim);
                } catch(Throwable t) {
                    gpuFailure=t;
                    System.out.println("[KAI-WHISPER-CUDA-ATTN] unavailable -> CPU fallback: "+rootMessage(t));
                }
            }
        }

        /** Encoder bidirectional MHA: Q/K/V are fused only for the CUDA kernel input. */
        public float[][] encoder(float[][] q,float[][] k,float[][] v) {
            if(cuda==null) return attend(q,k,v,heads,false);
            try {
                long t0=System.nanoTime();
                int tokens=q.length;
                if(tokens==0) return new float[0][state];
                if(k.length!=tokens||v.length!=tokens) throw new IllegalArgumentException("encoder MHA context mismatch");
                float[] qkv=new float[Math.multiplyExact(Math.multiplyExact(tokens,state),3)];
                for(int t=0;t<tokens;t++) {
                    if(q[t].length!=state||k[t].length!=state||v[t].length!=state)
                        throw new IllegalArgumentException("encoder MHA hidden mismatch");
                    int base=t*state*3;
                    System.arraycopy(q[t],0,qkv,base,state);
                    System.arraycopy(k[t],0,qkv,base+state,state);
                    System.arraycopy(v[t],0,qkv,base+2*state,state);
                }
                int scoreElements=Math.multiplyExact(Math.multiplyExact(tokens,heads),tokens);
                try(PhoenixCudaF32Primitives.Buffer dqkv=cuda.upload(qkv);
                    PhoenixCudaF32Primitives.Buffer scores=cuda.allocateFloats(scoreElements);
                    PhoenixCudaF32Primitives.Buffer dout=cuda.allocateFloats(Math.multiplyExact(tokens,state))) {
                    cuda.visionAttentionFusedQkvNoSync(dqkv,scores,dout,tokens,state,heads);
                    cuda.synchronize();
                    float[] flat=new float[Math.multiplyExact(tokens,state)];
                    cuda.downloadInto(dout,flat,flat.length);
                    float[][] out=new float[tokens][state];
                    for(int t=0;t<tokens;t++) System.arraycopy(flat,t*state,out[t],0,state);
                    encoderCalls++; gpuNanos+=System.nanoTime()-t0;
                    return out;
                }
            } catch(Throwable t) {
                failGpu(t,"ENCODER");
                return attend(q,k,v,heads,false);
            }
        }

        /** Uploads decoder cross-attention K/V once per layer in head-major layout. */
        public void prepareCross(int layer,float[][] k,float[][] v) {
            checkLayer(layer);
            if(cuda==null) return;
            try {
                closeCross(layer);
                if(k.length<=0||k.length!=v.length) throw new IllegalArgumentException("cross K/V context");
                int tokens=k.length;
                float[] hk=headMajor(k,tokens);
                float[] hv=headMajor(v,tokens);
                CrossState c=new CrossState();
                c.tokens=tokens;
                c.k=cuda.upload(hk); c.v=cuda.upload(hv);
                c.scores=cuda.allocateFloats(Math.multiplyExact(heads,tokens));
                c.probabilities=cuda.allocateFloats(Math.multiplyExact(heads,tokens));
                c.out=cuda.allocateFloats(state);
                cross[layer]=c;
            } catch(Throwable t) {
                failGpu(t,"CROSS_PREPARE");
            }
        }

        /** Decoder causal self-attention, with resident head-major KV cache. */
        public float[] self(int layer,float[] q,float[] k,float[] v,int position,
                            float[][] hostK,float[][] hostV) {
            checkLayer(layer);
            if(cuda==null) return attendOne(q,hostK,hostV,position+1,heads);
            try {
                long t0=System.nanoTime();
                SelfState s=self[layer];
                if(s==null) {
                    s=new SelfState();
                    s.k=cuda.allocateFloats(Math.multiplyExact(capacity,state));
                    s.v=cuda.allocateFloats(Math.multiplyExact(capacity,state));
                    s.scores=cuda.allocateFloats(Math.multiplyExact(heads,capacity));
                    s.probabilities=cuda.allocateFloats(Math.multiplyExact(heads,capacity));
                    s.out=cuda.allocateFloats(state);
                    self[layer]=s;
                }
                try(PhoenixCudaF32Primitives.Buffer dq=cuda.upload(q);
                    PhoenixCudaF32Primitives.Buffer dk=cuda.upload(k);
                    PhoenixCudaF32Primitives.Buffer dv=cuda.upload(v)) {
                    cuda.attentionMhaAppendQueryNoRope(dq,dk,dv,s.k,s.v,s.scores,s.probabilities,s.out,
                            position,capacity,heads,headDim);
                    float[] out=new float[state];
                    cuda.downloadInto(s.out,out,state);
                    selfCalls++; gpuNanos+=System.nanoTime()-t0;
                    return out;
                }
            } catch(Throwable t) {
                failGpu(t,"SELF");
                return attendOne(q,hostK,hostV,position+1,heads);
            }
        }

        /** Decoder non-causal cross-attention against static resident encoder K/V. */
        public float[] cross(int layer,float[] q,float[][] hostK,float[][] hostV) {
            checkLayer(layer);
            if(cuda==null) return attendOne(q,hostK,hostV,hostK.length,heads);
            try {
                long t0=System.nanoTime();
                CrossState c=cross[layer];
                if(c==null) {
                    prepareCross(layer,hostK,hostV);
                    c=cross[layer];
                    if(cuda==null||c==null) return attendOne(q,hostK,hostV,hostK.length,heads);
                }
                try(PhoenixCudaF32Primitives.Buffer dq=cuda.upload(q)) {
                    cuda.attentionMhaQueryNoRope(dq,c.k,c.v,c.scores,c.probabilities,c.out,
                            c.tokens,c.tokens,heads,headDim);
                    float[] out=new float[state];
                    cuda.downloadInto(c.out,out,state);
                    crossCalls++; gpuNanos+=System.nanoTime()-t0;
                    return out;
                }
            } catch(Throwable t) {
                failGpu(t,"CROSS");
                return attendOne(q,hostK,hostV,hostK.length,heads);
            }
        }

        /** Old device self-cache data is harmless because each decode restarts at position zero. */
        public void resetSelfCache() { }

        public String backend() { return cuda==null?(gpuFailure==null?"CPU_REFERENCE":"CPU_FALLBACK_AFTER_CUDA_ATTN"):"CUDA_MHA_SHARED_CONTEXT"; }
        public String metrics() {
            return String.format(Locale.ROOT,"attentionBackend=%s encoderCalls=%d selfCalls=%d crossCalls=%d attentionGpu.ms=%.1f%s",
                    backend(),encoderCalls,selfCalls,crossCalls,gpuNanos/1e6,
                    gpuFailure==null?"":" attentionFailure="+gpuFailure.getClass().getSimpleName());
        }

        private float[] headMajor(float[][] tokenMajor,int tokens) {
            float[] out=new float[Math.multiplyExact(tokens,state)];
            for(int t=0;t<tokens;t++) {
                if(tokenMajor[t].length!=state) throw new IllegalArgumentException("head-major hidden mismatch");
                for(int h=0;h<heads;h++) {
                    int src=h*headDim;
                    int dst=(h*tokens+t)*headDim;
                    System.arraycopy(tokenMajor[t],src,out,dst,headDim);
                }
            }
            return out;
        }

        private void checkLayer(int layer) { if(layer<0||layer>=layers) throw new IllegalArgumentException("attention layer "+layer); }

        private void failGpu(Throwable t,String stage) {
            if(cuda==null) return;
            gpuFailure=t;
            System.out.println("[KAI-WHISPER-CUDA-ATTN] FAILURE stage="+stage+" -> permanent CPU fallback: "+rootMessage(t));
            closeStates();
            try{cuda.close();}catch(Throwable ignored){}
            cuda=null;
        }

        private void closeCross(int layer) { if(cross[layer]!=null){try{cross[layer].close();}catch(Throwable ignored){} cross[layer]=null;} }
        private void closeStates() {
            for(int i=0;i<self.length;i++) { if(self[i]!=null){try{self[i].close();}catch(Throwable ignored){} self[i]=null;} }
            for(int i=0;i<cross.length;i++) closeCross(i);
        }

        @Override public void close() {
            if(closed) return; closed=true;
            closeStates();
            if(cuda!=null) try{cuda.close();}catch(Throwable ignored){}
            cuda=null;
        }
    }

    private static final class SelfState implements AutoCloseable {
        PhoenixCudaF32Primitives.Buffer k,v,scores,probabilities,out;
        @Override public void close(){ KAIWhisperAttention.close(out); KAIWhisperAttention.close(probabilities); KAIWhisperAttention.close(scores); KAIWhisperAttention.close(v); KAIWhisperAttention.close(k); }
    }
    private static final class CrossState implements AutoCloseable {
        int tokens; PhoenixCudaF32Primitives.Buffer k,v,scores,probabilities,out;
        @Override public void close(){ KAIWhisperAttention.close(out); KAIWhisperAttention.close(probabilities); KAIWhisperAttention.close(scores); KAIWhisperAttention.close(v); KAIWhisperAttention.close(k); }
    }
    private static void close(AutoCloseable x){if(x!=null)try{x.close();}catch(Exception ignored){}}

    private static void attendQuery(float[] q,float[][] k,float[][] v,int validKv,
                                    int heads,int causalLimit,float[] out) {
        int state=q.length;
        if(state%heads!=0) throw new IllegalArgumentException("state/head");
        int d=state/heads;
        double scale=1.0/Math.sqrt(d);
        float[] scores=new float[validKv];
        int limit=Math.min(validKv,causalLimit);
        for(int h=0;h<heads;h++) {
            int base=h*d;
            for(int kj=0;kj<validKv;kj++) {
                if(kj>=limit) { scores[kj]=Float.NEGATIVE_INFINITY; continue; }
                double dot=0.0;
                float[] kr=k[kj];
                for(int x=0;x<d;x++) dot+=q[base+x]*kr[base+x];
                scores[kj]=(float)(dot*scale);
            }
            KAIWhisperTensorMath.softmaxInPlace(scores);
            for(int x=0;x<d;x++) {
                double sum=0.0;
                for(int kj=0;kj<limit;kj++) sum+=scores[kj]*v[kj][base+x];
                out[base+x]=(float)sum;
            }
        }
    }

    private static String rootMessage(Throwable t){Throwable r=t;while(r.getCause()!=null)r=r.getCause();return r.getClass().getSimpleName()+(r.getMessage()==null?"":": "+r.getMessage());}
}
