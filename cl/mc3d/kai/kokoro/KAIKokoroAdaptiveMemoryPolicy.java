package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.KAINodeMemoryPolicy;
import cl.mc3d.kai.KAIRamInfo;

/**
 * Kokoro-specific footprint adapter over the generic Engine node-memory policy.
 * AVVA supplies the runtime's measured persistent host footprint; Engine remains
 * the authority for protected RAM and cache-vs-transient admission thresholds.
 */
final class KAIKokoroAdaptiveMemoryPolicy {
    private KAIKokoroAdaptiveMemoryPolicy() { }

    static long cacheTargetBytes(KAIRamInfo baseline, long residentHostBytes) {
        if (baseline == null || !baseline.available()) return Long.MAX_VALUE;
        return KAINodeMemoryPolicy.forRam(baseline).admissionTargetBytes(Math.max(0L, residentHostBytes));
    }

    static boolean cacheSafe(KAIRamInfo baseline, long effectiveFreeBytes, long residentHostBytes) {
        if (baseline == null || !baseline.available()) return true;
        return Math.max(0L, effectiveFreeBytes) >= cacheTargetBytes(baseline, residentHostBytes);
    }

    static long protectedFreeBytes(KAIRamInfo current) {
        if (current == null || !current.available()) return 0L;
        return KAINodeMemoryPolicy.forRam(current).protectedFreeBytes();
    }

    static boolean postUsePressure(KAIRamInfo current) {
        if (current == null || !current.available()) return false;
        return current.freeBytes() < protectedFreeBytes(current);
    }
}
