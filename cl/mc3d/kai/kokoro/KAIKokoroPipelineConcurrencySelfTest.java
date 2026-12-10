package cl.mc3d.kai.kokoro;

import java.lang.reflect.Method;
import java.nio.file.Path;

/** V6.45.13 structural contract for bounded multi-inflight preparation. */
public final class KAIKokoroPipelineConcurrencySelfTest {
    private KAIKokoroPipelineConcurrencySelfTest() {}

    public static void main(String[] args) throws Exception {
        require("V6.45.13".equals(KAISharedKokoroRuntime.VERSION), "shared runtime version");
        Method m = KAISharedKokoroRuntime.class.getMethod("prepareSynthesis",
                String.class, Path.class, double.class, String.class, int.class);
        require(m.getReturnType() == KAISharedKokoroRuntime.PreparedRequest.class, "parallel prepare return type");
        require(KAISharedKokoroRuntime.pipelineConvThreadBudget(16, 12, 2) == 8, "16c/2 prep budget");
        require(KAISharedKokoroRuntime.pipelineConvThreadBudget(8, 12, 2) == 4, "8c/2 prep budget");
        require(KAISharedKokoroRuntime.pipelineConvThreadBudget(4, 12, 4) == 1, "bounded minimum");
        System.out.println("[KAI-KOKORO-PIPELINE-CONCURRENCY-SELFTEST] PASS V6.45.13 prepParallelism=2 convBudget16c=8 cudaLane=SERIALIZED_PER_ENGINE");
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
