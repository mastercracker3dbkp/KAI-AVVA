package cl.mc3d.kai.whisper;

import cl.mc3d.phoenix.gpu.cuda.PhoenixCudaF32MatVec;

/** Projection backend used by the Whisper encoder/decoder. */
public interface KAIWhisperProjectionEngine extends AutoCloseable {
    float[] linear(float[] x, KAIWhisperTensor weight, KAIWhisperTensor bias);
    float[][] linear(float[][] x, KAIWhisperTensor weight, KAIWhisperTensor bias);
    String backend();
    /** Shared CUDA MatVec peer for same-context auxiliary kernels; null on CPU backends. */
    default PhoenixCudaF32MatVec cudaPeerOrNull() { return null; }
    default String metrics() { return backend(); }
    @Override default void close() { }
}
