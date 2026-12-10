package cl.mc3d.kai.kokoro;

import java.lang.reflect.Method;

/** V6.45.13 structural contract: explicit CUDA warmup exists without synthesis. */
public final class KAIKokoroCudaWarmupContractSelfTest {
    private KAIKokoroCudaWarmupContractSelfTest() { }

    public static void main(String[] args) throws Exception {
        Method modelWarmup = KAIKokoroModel.class.getMethod("warmupCuda", int.class, int.class);
        Method modelWarmed = KAIKokoroModel.class.getMethod("residentCudaWarmed");
        Method sharedWarmup = KAISharedKokoroRuntime.class.getMethod("warmupCuda", int.class, int.class);
        require(modelWarmup.getReturnType() == KAIKokoroModel.CudaWarmupInfo.class, "model warmup return");
        require(modelWarmed.getReturnType() == boolean.class, "model warmed return");
        require(sharedWarmup.getReturnType() == KAISharedKokoroRuntime.CudaWarmupInfo.class, "shared warmup return");
        require("V6.45.13".equals(KAISharedKokoroRuntime.VERSION), "shared runtime version");
        System.out.println("[KAI-KOKORO-CUDA-WARMUP-CONTRACT-SELFTEST] PASS V6.45.13 audioGenerated=false");
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
