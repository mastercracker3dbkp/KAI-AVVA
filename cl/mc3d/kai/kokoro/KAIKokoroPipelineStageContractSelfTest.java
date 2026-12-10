package cl.mc3d.kai.kokoro;

import java.lang.reflect.Method;
import java.nio.file.Path;

/** V6.45.13 structural contract for CPU-midpipe lookahead + ordered render. */
public final class KAIKokoroPipelineStageContractSelfTest {
    private KAIKokoroPipelineStageContractSelfTest() {}

    public static void main(String[] args) throws Exception {
        require("V6.45.13".equals(KAISharedKokoroRuntime.VERSION), "shared runtime version");
        Method prepareModel = KAIKokoroModel.class.getMethod("preparePhonemes", String.class, float[].class, double.class);
        Method renderModel = KAIKokoroModel.class.getMethod("synthesizePrepared", KAIKokoroModel.PreparedSynthesis.class);
        Method prepareRuntime = KAISharedKokoroRuntime.class.getMethod("prepareSynthesis", String.class, Path.class, double.class, String.class);
        Method renderRuntime = KAISharedKokoroRuntime.class.getMethod("synthesizePrepared", KAISharedKokoroRuntime.PreparedRequest.class);
        Method parallelPrepareRuntime = KAISharedKokoroRuntime.class.getMethod("prepareSynthesis", String.class, java.nio.file.Path.class, double.class, String.class, int.class);
        require(prepareModel.getReturnType() == KAIKokoroModel.PreparedSynthesis.class, "model prepare return type");
        require(renderModel.getReturnType() == KAIKokoroModel.Result.class, "model render return type");
        require(prepareRuntime.getReturnType() == KAISharedKokoroRuntime.PreparedRequest.class, "runtime prepare return type");
        require(renderRuntime.getReturnType() == KAIKokoroModel.Result.class, "runtime render return type");
        require(parallelPrepareRuntime.getReturnType() == KAISharedKokoroRuntime.PreparedRequest.class, "runtime parallel prepare return type");
        require(AutoCloseable.class.isAssignableFrom(KAISharedKokoroRuntime.PreparedRequest.class), "prepared request lease cleanup");
        System.out.println("[KAI-KOKORO-PIPELINE-STAGE-CONTRACT-SELFTEST] PASS V6.45.13"
                + " prepare=ALBERT_PLUS_CPU_MIDPIPE render=ORDERED_GENERATOR_AND_ISTFT");
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
