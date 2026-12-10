package cl.mc3d.kai.kokoro;

import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.LockSupport;

/** V6.45.13 certifies final closed-loop expansion, rollback and balance metrics. */
public final class KAIKokoroGpuArbiterCalibrationSelfTest {
    private KAIKokoroGpuArbiterCalibrationSelfTest() {}

    public static void main(String[] args) throws Exception {
        System.setProperty("kai.kokoro.cuda.arbiter.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.adaptive.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.skip.tokens", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.tokens", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.ema.alpha", "0.50");
        System.setProperty("kai.kokoro.cuda.arbiter.max.slowdown.additive.ms", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.max.slowdown.ratio", "2.00");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.ms", "20");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.interval.tokens", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.window.tokens", "8");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.healthy.windows", "1");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.cooldown.windows", "1");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.min.ms", "8");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.max.ms", "32");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.step.ms", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.min.interval.tokens", "2");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.max.interval.tokens", "6");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.expand.max.ema.ratio", "1.60");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.expand.max.bad.ratio", "0.50");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.hold.max.ema.ratio", "1.80");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.hold.max.bad.ratio", "0.60");
        System.setProperty("kai.kokoro.cuda.arbiter.generator.burst.autotune.starvation.wait.ratio", "0.10");
        System.setProperty("kai.kokoro.cuda.arbiter.cert.max.ema.ratio", "1.50");
        System.setProperty("kai.kokoro.cuda.arbiter.cert.max.bad.ratio", "0.50");
        System.setProperty("kai.kokoro.cuda.arbiter.cert.max.generator.wait.ratio", "1.0");

        try (KAIKokoroGpuArbiter.DecodeSession ignored = KAIKokoroGpuArbiter.beginDecodeSession()) {
            for (int i = 0; i < 4; i++) tokenForMillis(5);
            require(KAIKokoroGpuArbiter.adaptiveSnapshot().baselineMs() > 0.0d, "baseline missing");

            KAIKokoroGpuArbiter.generatorRequestBegin();
            try {
                for (int i = 0; i < 8; i++) tokenWithGeneratorWait(5);
                KAIKokoroGpuArbiter.AdaptiveSnapshot expanded = KAIKokoroGpuArbiter.adaptiveSnapshot();
                require(expanded.generatorCurrentBurstMs() > 20, "healthy/starved window did not expand burst");
                require(expanded.generatorTuneExpands() >= 1, "expand counter missing");
                require(expanded.generatorTuneWindows() >= 1, "tune window counter missing");
                require(expanded.generatorHealthyWindows() >= 1, "healthy window counter missing");
                require(expanded.generatorActiveMillis() > 0L, "generator active wall missing");
                require(expanded.generatorWaitRatio() > 0.0d, "generator wait ratio missing");

                for (int i = 0; i < 8; i++) tokenWithGeneratorWait(40);
                KAIKokoroGpuArbiter.AdaptiveSnapshot contracted = KAIKokoroGpuArbiter.adaptiveSnapshot();
                require(contracted.generatorCurrentBurstMs() <= expanded.generatorCurrentBurstMs(), "pressure did not rollback/contract burst");
                require(contracted.generatorTuneContracts() >= 1, "contract counter missing");
                require(contracted.generatorPressureWindows() >= 1, "pressure window counter missing");
                require(contracted.generatorRollbacks() >= 1 || contracted.generatorCurrentIntervalTokens() >= expanded.generatorCurrentIntervalTokens(),
                        "pressure neither rolled back nor widened interval");
            } finally {
                KAIKokoroGpuArbiter.generatorRequestEnd();
            }
            KAIKokoroGpuArbiter.AdaptiveSnapshot end = KAIKokoroGpuArbiter.adaptiveSnapshot();
            require(end.generatorActive() == 0, "generator active lifetime leaked");
            require(end.generatorActiveMillis() > 0L, "final generator active wall missing");
            require(!end.generatorCalibrationPhase().isBlank(), "calibration phase missing");
        }

        System.out.println("[KAI-KOKORO-GPU-ARBITER-CALIBRATION-SELFTEST] PASS V6.45.13");
    }

    private static void tokenForMillis(long millis) {
        KAIKokoroGpuArbiter.llamaDecodeBegin();
        try { LockSupport.parkNanos(TimeUnit.MILLISECONDS.toNanos(millis)); }
        finally { KAIKokoroGpuArbiter.llamaDecodeEnd(); }
    }

    private static void tokenWithGeneratorWait(long millis) throws Exception {
        KAIKokoroGpuArbiter.llamaDecodeBegin();
        Thread waiter = new Thread(() -> KAIKokoroGpuArbiter.yieldToLlama("selftest", null), "kokoro-wait-selftest");
        waiter.start();
        try { LockSupport.parkNanos(TimeUnit.MILLISECONDS.toNanos(millis)); }
        finally { KAIKokoroGpuArbiter.llamaDecodeEnd(); }
        waiter.join(1000L);
        require(!waiter.isAlive(), "waiter did not resume");
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
