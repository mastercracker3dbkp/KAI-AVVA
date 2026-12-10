package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.*;

/**
 * V6.41.0 post-eviction certification for Kokoro TRANSIENT owners.
 *
 * <p>The authoritative lifecycle checks are lease/registry/residency state and
 * the explicit AVVA cleanup facts. Physical RAM/VRAM are sampled as diagnostics
 * only: the JVM, OS page cache and CUDA driver may retain reusable arenas even
 * after the Kokoro owner has released every resource it controls.</p>
 */
final class KAIKokoroReleaseCertification {
    private KAIKokoroReleaseCertification() { }

    record CleanupFacts(boolean modelClosed, boolean cudaSessionClosed,
                        boolean legacyCudaStateReleased, boolean hostReferencesReleased,
                        boolean voiceReferencesReleased, boolean localServerReleased,
                        long weightNormCacheBytesAfter,
                        long cudaResidentBytesAfter) { }

    record Result(boolean passed, boolean leaseReleased, boolean runtimeRegistered,
                  boolean residencyPresent, CleanupFacts cleanup,
                  KAINodeResourceSnapshot before, KAINodeResourceSnapshot after) { }

    static Result certify(KAIModelKey key, KAINodeResourceSnapshot before, CleanupFacts cleanup) {
        int samples=Math.max(1,Integer.getInteger("kai.kokoro.eviction.cert.samples",3));
        long delayMs=Math.max(0L,Long.getLong("kai.kokoro.eviction.cert.sampleDelayMs",25L));
        KAINodeResourceSnapshot after=null;
        for(int i=0;i<samples;i++){
            after=KAINodeResourceSnapshot.capture(0);
            if(i+1<samples&&delayMs>0L){
                try{Thread.sleep(delayMs);}catch(InterruptedException e){Thread.currentThread().interrupt();break;}
            }
        }
        if(after==null)after=KAINodeResourceSnapshot.capture(0);
        boolean leaseReleased=KAIModelResidencyManager.ownerLeaseReleased(key);
        boolean registered=KAIModelRuntimeRegistry.registered(key.id());
        boolean residencyPresent=KAIModelResidencyManager.find(key).isPresent();
        boolean cleanupOk=cleanup!=null&&cleanup.modelClosed()&&cleanup.cudaSessionClosed()
                &&cleanup.legacyCudaStateReleased()&&cleanup.hostReferencesReleased()
                &&cleanup.voiceReferencesReleased()&&cleanup.localServerReleased()
                &&cleanup.weightNormCacheBytesAfter()==0L
                &&cleanup.cudaResidentBytesAfter()==0L;
        boolean pass=leaseReleased&&!registered&&!residencyPresent&&cleanupOk;
        long ramBefore=before==null?0L:before.ramFreeBytes();
        long vramBefore=before==null?0L:before.vramFreeBytes();
        long ramAfter=after.ramFreeBytes();
        long vramAfter=after.vramFreeBytes();
        System.out.println("[KAI-KOKORO-EVICTION-CERT] stage=POST_EVICTION status="+(pass?"PASS":"FAIL")+
                " model="+key.id()+
                " leaseReleased="+leaseReleased+
                " runtimeRegistered="+registered+
                " residencyPresent="+residencyPresent+
                " modelClosed="+(cleanup!=null&&cleanup.modelClosed())+
                " cudaSessionClosed="+(cleanup!=null&&cleanup.cudaSessionClosed())+
                " legacyCudaStateReleased="+(cleanup!=null&&cleanup.legacyCudaStateReleased())+
                " hostReferencesReleased="+(cleanup!=null&&cleanup.hostReferencesReleased())+
                " voiceReferencesReleased="+(cleanup!=null&&cleanup.voiceReferencesReleased())+
                " localServerReleased="+(cleanup!=null&&cleanup.localServerReleased())+
                " weightNormCacheBytesAfter="+(cleanup==null?-1L:cleanup.weightNormCacheBytesAfter())+
                " cudaResidentBytesAfter="+(cleanup==null?-1L:cleanup.cudaResidentBytesAfter())+
                " ramFreeBefore="+ramBefore+" ramFreeAfter="+ramAfter+" ramDelta="+(ramAfter-ramBefore)+
                " vramFreeBefore="+vramBefore+" vramFreeAfter="+vramAfter+" vramDelta="+(vramAfter-vramBefore)+
                " nodeResidentModels="+after.residentModels()+" nodeActiveModels="+after.activeModels()+
                " nodeReclaimableModels="+after.reclaimableModels());
        if(!pass&&Boolean.getBoolean("kai.kokoro.eviction.cert.strict"))
            throw new IllegalStateException("Kokoro post-eviction certification failed for "+key.id());
        return new Result(pass,leaseReleased,registered,residencyPresent,cleanup,before,after);
    }
}
