package cl.mc3d.kai.kokoro;

import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.LockSupport;

/** V6.45.13 certifies the longer/more frequent generator-specific burst lane. */
public final class KAIKokoroGpuArbiterGeneratorBurstSelfTest {
    private KAIKokoroGpuArbiterGeneratorBurstSelfTest() {}

    public static void main(String[] args) {
        System.setProperty("kai.kokoro.cuda.arbiter.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.adaptive.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.skip.tokens", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.tokens", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.interval.tokens", "1");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.ms", "28");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.reduced.ms", "12");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.full.max.bad.ratio", "0.50");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.full.max.ema.ratio", "2.0");

        try (KAIKokoroGpuArbiter.DecodeSession ignored = KAIKokoroGpuArbiter.beginDecodeSession()) {
            for (int i = 0; i < 4; i++) tokenForMillis(2);
            require(KAIKokoroGpuArbiter.adaptiveSnapshot().baselineMs() > 0.0, "baseline missing");

            KAIKokoroGpuArbiter.generatorRequestBegin();
            long begin = System.nanoTime();
            KAIKokoroGpuArbiter.beforeLlamaDecode();
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - begin);
            KAIKokoroGpuArbiter.generatorRequestEnd();

            KAIKokoroGpuArbiter.AdaptiveSnapshot state = KAIKokoroGpuArbiter.adaptiveSnapshot();
            require(state.generatorBurstGrants() >= 1, "generator burst was not granted");
            require(state.generatorRequestedBurstMillis() >= 28L, "generator burst budget missing");
            require(state.generatorLlamaBurstWaitMillis() >= 15L, "Llama did not reserve generator window");
            require(elapsedMs >= 15L, "generator-specific beforeLlamaDecode window too short");
            require(state.generatorActive() == 0, "generator active lifetime leaked");
            require(!state.hardTailSuspend(), "stable generator burst must not enter hard tail");
        }

        System.out.println("[KAI-KOKORO-GPU-ARBITER-GENERATOR-BURST-SELFTEST] PASS V6.45.13");
    }

    private static void tokenForMillis(long millis) {
        KAIKokoroGpuArbiter.llamaDecodeBegin();
        try { LockSupport.parkNanos(TimeUnit.MILLISECONDS.toNanos(millis)); }
        finally { KAIKokoroGpuArbiter.llamaDecodeEnd(); }
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
