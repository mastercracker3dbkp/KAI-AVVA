package cl.mc3d.kai.kokoro;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.LockSupport;

/** V6.45.13 certifies baseline calibration and temporary recovery suspension. */
public final class KAIKokoroGpuArbiterAdaptiveSelfTest {
    private KAIKokoroGpuArbiterAdaptiveSelfTest() {}

    public static void main(String[] args) throws Exception {
        System.setProperty("kai.kokoro.cuda.arbiter.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.adaptive.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.skip.tokens", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.tokens", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.max.slowdown.ratio", "1.10");
        System.setProperty("kai.kokoro.cuda.arbiter.max.slowdown.additive.ms", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.recovery.ms", "120");
        System.setProperty("kai.kokoro.cuda.arbiter.recovery.severe.ms", "120");
        System.setProperty("kai.kokoro.cuda.arbiter.severe.slowdown.ratio", "8.0");
        System.setProperty("kai.kokoro.cuda.arbiter.hard.suspend.min.tokens", "64");

        try (KAIKokoroGpuArbiter.DecodeSession ignored = KAIKokoroGpuArbiter.beginDecodeSession()) {
            for (int i = 0; i < 4; i++) tokenForMillis(2);
            KAIKokoroGpuArbiter.AdaptiveSnapshot calibrated = KAIKokoroGpuArbiter.adaptiveSnapshot();
            require(calibrated.calibrationSamples() == 4, "calibration sample count");
            require(calibrated.baselineMs() > 0.0, "baseline missing");

            tokenForMillis(12);
            KAIKokoroGpuArbiter.AdaptiveSnapshot bad = KAIKokoroGpuArbiter.adaptiveSnapshot();
            require(bad.badTokens() >= 1, "bad token not detected");
            require(bad.recoverySuspensions() >= 1, "recovery suspension not armed");
            require(bad.remainingRecoveryMs() > 0L, "recovery window missing");

            AtomicBoolean returned = new AtomicBoolean(false);
            CountDownLatch started = new CountDownLatch(1);
            Thread t = new Thread(() -> {
                started.countDown();
                KAIKokoroGpuArbiter.yieldToLlama("adaptive-selftest", null);
                returned.set(true);
            }, "kokoro-adaptive-selftest");
            t.start();
            require(started.await(1, TimeUnit.SECONDS), "worker did not start");
            Thread.sleep(5L);
            require(!returned.get(), "Kokoro must respect recovery suspension");
            t.join(1000L);
            require(returned.get(), "Kokoro must resume after recovery window");
        }

        KAIKokoroGpuArbiter.AdaptiveSnapshot finalState = KAIKokoroGpuArbiter.adaptiveSnapshot();
        require(!finalState.hardTailSuspend(), "session close must release hard tail state");
        System.out.println("[KAI-KOKORO-GPU-ARBITER-ADAPTIVE-SELFTEST] PASS V6.45.13 "
                + finalState.summary());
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
