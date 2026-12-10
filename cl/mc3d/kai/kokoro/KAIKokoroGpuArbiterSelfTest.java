package cl.mc3d.kai.kokoro;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/** V6.45.13 contract: Llama decode priority makes Kokoro drain and wait. */
public final class KAIKokoroGpuArbiterSelfTest {
    private KAIKokoroGpuArbiterSelfTest() {}

    public static void main(String[] args) throws Exception {
        System.setProperty("kai.kokoro.cuda.arbiter.enabled", "true");
        KAIKokoroGpuArbiter.Snapshot before = KAIKokoroGpuArbiter.snapshot();
        AtomicInteger drains = new AtomicInteger();
        AtomicBoolean returned = new AtomicBoolean();
        CountDownLatch started = new CountDownLatch(1);

        KAIKokoroGpuArbiter.llamaDecodeBegin();
        Thread t = new Thread(() -> {
            started.countDown();
            KAIKokoroGpuArbiter.yieldToLlama("selftest", drains::incrementAndGet);
            returned.set(true);
        }, "kokoro-arbiter-selftest");
        t.start();
        require(started.await(1, TimeUnit.SECONDS), "worker did not start");
        Thread.sleep(20L);
        require(!returned.get(), "Kokoro must wait while Llama decode is active");
        require(drains.get() == 1, "Kokoro must drain exactly once before waiting");
        KAIKokoroGpuArbiter.llamaDecodeEnd();
        t.join(1000L);
        require(returned.get(), "Kokoro must resume after Llama decode ends");

        KAIKokoroGpuArbiter.Snapshot delta = KAIKokoroGpuArbiter.snapshot().delta(before);
        require(delta.llamaWindows() >= 1, "missing Llama window");
        require(delta.kokoroYields() >= 1, "missing Kokoro yield");
        require(delta.kokoroDrains() >= 1, "missing Kokoro drain");
        require(delta.kokoroWaitNanos() > 0L, "missing Kokoro wait time");
        System.out.println("[KAI-KOKORO-GPU-ARBITER-SELFTEST] PASS V6.45.13 llamaPriority=true drains="
                + delta.kokoroDrains() + " waitMs=" + delta.waitMillis());
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
