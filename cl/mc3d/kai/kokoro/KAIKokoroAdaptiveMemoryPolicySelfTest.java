package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.KAIRamInfo;

/** Deterministic contract test for V6.41.0 cache-vs-transient Kokoro decisions. */
public final class KAIKokoroAdaptiveMemoryPolicySelfTest {
    private KAIKokoroAdaptiveMemoryPolicySelfTest() { }

    public static void main(String[] args) {
        long gib=1024L*1024L*1024L;
        long mib=1024L*1024L;
        KAIRamInfo baseline=new KAIRamInfo(true, 4_950L*mib, 15_828L*mib, "TEST");
        long smallResident=312L*mib;
        long expandedResident=760L*mib;
        require(KAIKokoroAdaptiveMemoryPolicy.cacheSafe(baseline,baseline.freeBytes(),smallResident),
                "small cached footprint should remain cache-safe");
        require(!KAIKokoroAdaptiveMemoryPolicy.cacheSafe(baseline,baseline.freeBytes(),expandedResident),
                "expanded checkpoint+WeightNorm footprint must downgrade to transient");

        KAIRamInfo postUseLow=new KAIRamInfo(true, 3_100L*mib, 15_828L*mib, "TEST");
        require(KAIKokoroAdaptiveMemoryPolicy.postUsePressure(postUseLow),
                "post-use RAM below protected floor must force transient eviction");
        KAIRamInfo postUseHigh=new KAIRamInfo(true, 8L*gib, 15_828L*mib, "TEST");
        require(!KAIKokoroAdaptiveMemoryPolicy.postUsePressure(postUseHigh),
                "healthy post-use RAM should preserve cache");

        System.out.println("[KAI-KOKORO-ADAPTIVE-MEMORY-SELFTEST] PASS V6.41.0"
                + " protectedFloor="+KAIKokoroAdaptiveMemoryPolicy.protectedFreeBytes(postUseLow));
    }

    private static void require(boolean ok,String message){if(!ok)throw new AssertionError(message);}
}
