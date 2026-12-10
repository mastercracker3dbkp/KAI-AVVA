package cl.mc3d.kai.kokoro;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.LockSupport;

/** V6.45.13 certifies automatic hard-tail fallback under sustained contention. */
public final class KAIKokoroGpuArbiterHardTailSelfTest {
    private KAIKokoroGpuArbiterHardTailSelfTest() {}

    public static void main(String[] args) throws Exception {
        System.setProperty("kai.kokoro.cuda.arbiter.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.adaptive.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.skip.tokens", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.tokens", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.max.slowdown.ratio", "1.05");
        System.setProperty("kai.kokoro.cuda.arbiter.max.slowdown.additive.ms", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.recovery.ms", "50");
        System.setProperty("kai.kokoro.cuda.arbiter.recovery.severe.ms", "50");
        System.setProperty("kai.kokoro.cuda.arbiter.severe.slowdown.ratio", "8.0");
        System.setProperty("kai.kokoro.cuda.arbiter.hard.suspend.min.tokens", "16");
        System.setProperty("kai.kokoro.cuda.arbiter.hard.suspend.bad.ratio", "0.25");
        System.setProperty("kai.kokoro.cuda.arbiter.hard.suspend.ema.ratio", "1.10");

        KAIKokoroGpuArbiter.DecodeSession session = KAIKokoroGpuArbiter.beginDecodeSession();
        Thread waiter = null;
        AtomicBoolean returned = new AtomicBoolean(false);
        try {
            for (int i = 0; i < 4; i++) tokenForMillis(1);
            for (int i = 0; i < 16; i++) tokenForMillis(5);
            KAIKokoroGpuArbiter.AdaptiveSnapshot state = KAIKokoroGpuArbiter.adaptiveSnapshot();
            require(state.hardTailSuspend(), "hard-tail fallback was not armed");
            require(state.hardSuspensions() >= 1, "hard suspension metric missing");

            CountDownLatch started = new CountDownLatch(1);
            waiter = new Thread(() -> {
                started.countDown();
                KAIKokoroGpuArbiter.yieldToLlama("hard-tail-selftest", null);
                returned.set(true);
            }, "kokoro-hard-tail-selftest");
            waiter.start();
            require(started.await(1, TimeUnit.SECONDS), "waiter did not start");
            Thread.sleep(20L);
            require(!returned.get(), "Kokoro must remain suspended during hard-tail mode");
        } finally {
            session.close();
        }
        if (waiter != null) waiter.join(1000L);
        require(returned.get(), "Kokoro must resume after Llama generation closes");
        require(!KAIKokoroGpuArbiter.adaptiveSnapshot().hardTailSuspend(), "hard-tail state must clear on close");
        System.out.println("[KAI-KOKORO-GPU-ARBITER-HARD-TAIL-SELFTEST] PASS V6.45.13");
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
