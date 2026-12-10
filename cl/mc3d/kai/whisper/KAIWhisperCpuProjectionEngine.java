package cl.mc3d.kai.whisper;

/** Exact CPU fallback over mapped F32/F16/Q4_2 tensors. */
public final class KAIWhisperCpuProjectionEngine implements KAIWhisperProjectionEngine {
    @Override public float[] linear(float[] x, KAIWhisperTensor w, KAIWhisperTensor b) {
        return KAIWhisperGGMLMath.linear(x,w,b);
    }
    @Override public float[][] linear(float[][] x, KAIWhisperTensor w, KAIWhisperTensor b) {
        return KAIWhisperGGMLMath.linear(x,w,b);
    }
    @Override public String backend() { return "CPU_GGML_REFERENCE"; }
}
