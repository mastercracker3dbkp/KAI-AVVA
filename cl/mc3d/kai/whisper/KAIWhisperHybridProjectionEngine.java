package cl.mc3d.kai.whisper;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;

/** CUDA-first projection engine with permanent CPU fallback after the first CUDA failure. */
public final class KAIWhisperHybridProjectionEngine implements KAIWhisperProjectionEngine {
    private KAIWhisperProjectionEngine active;
    private final KAIWhisperCpuProjectionEngine cpu=new KAIWhisperCpuProjectionEngine();
    private Throwable cudaFailure;

    public KAIWhisperHybridProjectionEngine() {
        try { active=new KAIWhisperCudaProjectionEngine(); }
        catch(Throwable t) {
            cudaFailure=t; active=cpu;
            System.out.println("[KAI-WHISPER-CUDA] unavailable -> CPU fallback: "+t);
        }
    }

    @Override public float[] linear(float[] x,KAIWhisperTensor w,KAIWhisperTensor b) {
        try { return active.linear(x,w,b); }
        catch(Throwable t) { failCuda(t); return cpu.linear(x,w,b); }
    }
    @Override public float[][] linear(float[][] x,KAIWhisperTensor w,KAIWhisperTensor b) {
        try { return active.linear(x,w,b); }
        catch(Throwable t) { failCuda(t); return cpu.linear(x,w,b); }
    }
    private void failCuda(Throwable t) {
        if(active==cpu) throw t instanceof RuntimeException r?r:new IllegalStateException(t);
        cudaFailure=t;
        System.out.println("[KAI-WHISPER-CUDA] FAILURE -> permanent CPU projection fallback tensor-path: "+t);
        try{active.close();}catch(Throwable ignored){}
        active=cpu;
    }
    @Override public String backend() { return active==cpu?(cudaFailure==null?cpu.backend():"CPU_FALLBACK_AFTER_CUDA"):active.backend(); }
    @Override public PhoenixCudaF32MatVec cudaPeerOrNull() { return active==cpu?null:active.cudaPeerOrNull(); }
    @Override public String metrics() { return active.metrics()+(cudaFailure==null?"":" cudaFailure="+cudaFailure.getClass().getSimpleName()); }
    @Override public void close() { try{active.close();}catch(Throwable ignored){} }
}
