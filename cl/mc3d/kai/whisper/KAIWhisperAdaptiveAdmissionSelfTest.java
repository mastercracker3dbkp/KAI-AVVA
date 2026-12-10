package cl.mc3d.kai.whisper;

import cl.mc3d.kai.*;
import java.nio.file.Path;

/** Certifies V6.42.2 Whisper low-RAM CACHED -> TRANSIENT admission. */
public final class KAIWhisperAdaptiveAdmissionSelfTest {
    private KAIWhisperAdaptiveAdmissionSelfTest() { }

    public static void main(String[] args) {
        String oldFree=System.getProperty("kai.ram.freeBytes.override");
        String oldTotal=System.getProperty("kai.ram.totalBytes.override");
        try {
            long total=16989728768L;
            long free=2281771008L;      // production trace from 2026-09-29
            long model=491852932L;       // whisper medium q4_2 trace
            System.setProperty("kai.ram.totalBytes.override",Long.toString(total));
            System.setProperty("kai.ram.freeBytes.override",Long.toString(free));

            KAIModelKey key=KAIModelKey.of("WHISPER_GGML",Path.of("whisper-adaptive-selftest.bin"));
            long gpuHostWorkingSet=1280L*1024L*1024L;
            KAIResourceManager.HostExecutionAdmission a=KAIResourceManager.admitHostForExecution(
                    key,model,KAIModelRetentionMode.CACHED,true,gpuHostWorkingSet,"WHISPER_GPU_PRIMARY");
            require(a.effectiveRetention()==KAIModelRetentionMode.TRANSIENT,
                    "Whisper CACHED must downgrade to TRANSIENT under the reported RAM pressure");
            require(!a.fullPageInAllowed(),"Transient Whisper must not be admitted as cache-safe");
            require(a.effectiveFreeBytes()>=a.executionFloorBytes(),
                    "The Whisper GPU host working-set floor must remain satisfied");
            require(a.executionFloorBytes()==gpuHostWorkingSet,
                    "Whisper GPU must use its certified host working-set floor");

            boolean genericRejected=false;
            try {
                KAIResourceManager.admitHostForExecution(key,model,KAIModelRetentionMode.CACHED,true);
            } catch (KAILocalResourceAdmissionException expected) {
                genericRejected="INSUFFICIENT_TRANSIENT_EXECUTION_HEADROOM".equals(expected.reasonCode());
            }
            require(genericRejected,"Generic admission must remain strict at the same free RAM");

            boolean pinnedRejected=false;
            try {
                KAIResourceManager.admitHostForExecution(key,model,KAIModelRetentionMode.PINNED,false);
            } catch (KAILocalResourceAdmissionException expected) {
                pinnedRejected="PINNED_REQUIRES_CACHE_SAFE_RAM".equals(expected.reasonCode());
            }
            require(pinnedRejected,"PINNED Whisper must remain strict");

            System.out.println("[KAI-WHISPER-ADAPTIVE-ADMISSION-SELFTEST] PASS V6.42.2"
                    +" free="+free+" model="+model
                    +" executionFloor="+a.executionFloorBytes()
                    +" effectiveRetention="+a.effectiveRetention()
                    +" fullPageInAllowed="+a.fullPageInAllowed());
        } finally {
            restore("kai.ram.freeBytes.override",oldFree);
            restore("kai.ram.totalBytes.override",oldTotal);
        }
    }

    private static void require(boolean condition,String message){if(!condition)throw new AssertionError(message);}
    private static void restore(String key,String value){if(value==null)System.clearProperty(key);else System.setProperty(key,value);}
}
