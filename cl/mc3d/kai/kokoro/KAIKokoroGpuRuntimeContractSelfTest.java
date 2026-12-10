package cl.mc3d.kai.kokoro;

/** V6.45.13 certifies the runtime handshake exported to Phoenix. */
public final class KAIKokoroGpuRuntimeContractSelfTest {
    private KAIKokoroGpuRuntimeContractSelfTest() {}

    public static void main(String[] args) {
        KAIKokoroGpuArbiter.RuntimeContract c = KAIKokoroGpuArbiter.runtimeContract();
        require("V6.45.13".equals(c.version()), "version");
        require(c.apiLevel() == 64513, "api level");
        require("LLAMA_DECODE_PRIORITY_CLOSED_LOOP_FINAL_CALIBRATION".equals(c.policy()), "policy");
        require(c.generatorAware(), "generatorAware");
        require(c.closedLoop(), "closedLoop");
        require(c.balanceMetricsV2(), "balanceMetricsV2");
        require(c.finalCalibration(), "finalCalibration");
        require(c.adaptiveSnapshotType().endsWith("KAIKokoroGpuArbiter$AdaptiveSnapshot"), "snapshot type");
        require(c.classSource() != null && !c.classSource().isBlank(), "class source");
        System.out.println("[KAI-KOKORO-GPU-RUNTIME-CONTRACT-SELFTEST] PASS V6.45.13"
                + " api=" + c.apiLevel()
                + " policy=" + c.policy()
                + " classSource=" + c.classSource());
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new AssertionError(message);
    }
}
