package cl.mc3d.kai.kokoro;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.LockSupport;

/** V6.45.13 certifies a bounded Kokoro opportunity window between Llama tokens. */
public final class KAIKokoroGpuArbiterBudgetedBurstSelfTest {
    private KAIKokoroGpuArbiterBudgetedBurstSelfTest() {}

    public static void main(String[] args) throws Exception {
        System.setProperty("kai.kokoro.cuda.arbiter.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.adaptive.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.enabled", "true");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.skip.tokens", "0");
        System.setProperty("kai.kokoro.cuda.arbiter.calibration.tokens", "4");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.interval.tokens", "2");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.ms", "15");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.reduced.ms", "7");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.demand.lease.ms", "500");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.full.max.bad.ratio", "0.20");
        System.setProperty("kai.kokoro.cuda.arbiter.burst.full.max.ema.ratio", "2.0");

        try (KAIKokoroGpuArbiter.DecodeSession ignored = KAIKokoroGpuArbiter.beginDecodeSession()) {
            for (int i = 0; i < 4; i++) tokenForMillis(2);
            require(KAIKokoroGpuArbiter.adaptiveSnapshot().baselineMs() > 0.0, "baseline missing");

            CountDownLatch started = new CountDownLatch(1);
            AtomicBoolean waiterReturned = new AtomicBoolean(false);
            KAIKokoroGpuArbiter.llamaDecodeBegin();
            Thread waiter = new Thread(() -> {
                started.countDown();
                KAIKokoroGpuArbiter.yieldToLlama("burst-selftest", null);
                waiterReturned.set(true);
            }, "kokoro-burst-selftest");
            waiter.start();
            require(started.await(1, TimeUnit.SECONDS), "waiter did not start");
            Thread.sleep(5L);
            require(!waiterReturned.get(), "Kokoro should be waiting for active Llama");
            KAIKokoroGpuArbiter.llamaDecodeEnd();
            waiter.join(1000L);
            require(waiterReturned.get(), "Kokoro did not resume after Llama token");

            long begin = System.nanoTime();
            KAIKokoroGpuArbiter.beforeLlamaDecode();
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - begin);
            KAIKokoroGpuArbiter.AdaptiveSnapshot state = KAIKokoroGpuArbiter.adaptiveSnapshot();
            require(state.burstGrants() >= 1, "budgeted burst was not granted");
            require(state.requestedBurstMillis() >= 15L, "requested burst budget missing");
            require(state.llamaBurstWaitMillis() >= 8L, "Llama did not yield a meaningful burst window");
            require(elapsedMs >= 8L, "beforeLlamaDecode did not reserve the window");
            require(!state.hardTailSuspend(), "stable burst test must not enter hard tail");
        }

        System.out.println("[KAI-KOKORO-GPU-ARBITER-BUDGETED-BURST-SELFTEST] PASS V6.45.13");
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
