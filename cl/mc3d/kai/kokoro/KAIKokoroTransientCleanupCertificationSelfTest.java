package cl.mc3d.kai.kokoro;

import cl.mc3d.kai.*;
import java.nio.file.*;
import java.util.Comparator;
import java.util.Map;
import java.util.concurrent.atomic.*;

/**
 * V6.41.0 deterministic repeated Kokoro TRANSIENT cleanup certification.
 * Exercises the Engine lease/registry lifecycle twelve times without requiring
 * the real 82M checkpoint or a CUDA device; production runs add real RAM/VRAM
 * diagnostics through KAIKokoroReleaseCertification.
 */
public final class KAIKokoroTransientCleanupCertificationSelfTest {
    private KAIKokoroTransientCleanupCertificationSelfTest() { }

    public static void main(String[] args) throws Exception {
        String oldHome=System.getProperty("kai.home");
        String oldInstance=System.getProperty("kai.instance.id");
        String oldNode=System.getProperty("kai.node.id");
        String oldSamples=System.getProperty("kai.kokoro.eviction.cert.samples");
        Path home=Files.createTempDirectory("kai-kokoro-transient-cert-");
        KAINodeRuntime runtime=null;
        final int cycles=12;
        try{
            System.setProperty("kai.home",home.toString());
            System.setProperty("kai.instance.id","kokoro-cleanup-cert-instance");
            System.setProperty("kai.node.id","kokoro-cleanup-cert-node");
            System.setProperty("kai.kokoro.eviction.cert.samples","1");
            KAIHome.initialize();
            runtime=KAINodeRuntime.start();
            Path model=home.resolve("kokoro-selftest.pth");
            Files.write(model,new byte[32*1024]);
            KAIModelKey key=KAIModelKey.of("KOKORO",model,Map.of("config","selftest"));

            for(int cycle=1;cycle<=cycles;cycle++){
                final int n=cycle;
                require(KAIModelResidencyManager.find(key).isEmpty(),"cycle "+n+": stale owner before reload");
                KAIModelLease lease=KAIModelResidencyManager.tryAcquire(key,runtime)
                        .orElseThrow(()->new AssertionError("cycle "+n+": cannot acquire Kokoro lease"));
                lease.configurePressureRetention(KAIModelRetentionMode.TRANSIENT,"CERT_LOW_RAM");
                lease.markPlacement(new KAIModelPlacementDecision(KAIModelPlacement.GPU,0,"CERT_GPU",
                        key.size(),key.size()+1024L,key.size()+4096L,key.size()+8192L,256L,256L,"CERT"));
                lease.markState(KAIModelResidencyState.GPU_RESIDENT);

                AtomicLong hostBytes=new AtomicLong(760L*1024L*1024L);
                AtomicLong vramBytes=new AtomicLong(450L*1024L*1024L);
                AtomicReference<KAIKokoroReleaseCertification.CleanupFacts> facts=new AtomicReference<>();
                KAINodeResourceSnapshot before=KAINodeResourceSnapshot.capture(0);
                try(KAIModelRuntimeRegistry.Registration ignored=KAIModelRuntimeRegistry.register(lease,()->{
                    hostBytes.set(0L);vramBytes.set(0L);
                    facts.set(new KAIKokoroReleaseCertification.CleanupFacts(true,true,true,true,true,true,0L,0L));
                })){
                    try(KAIModelUse use=lease.beginTask()){
                        require(lease.activeTasks()==1,"cycle "+n+": task not active");
                    }
                    require(lease.activeTasks()==0&&lease.canEvict(),"cycle "+n+": lease not idle/evictable");
                    require(KAIModelRuntimeRegistry.evictLocal(key.id()),"cycle "+n+": eviction rejected");
                    KAIKokoroReleaseCertification.Result cert=KAIKokoroReleaseCertification.certify(key,before,facts.get());
                    require(cert.passed(),"cycle "+n+": certification failed");
                    require(hostBytes.get()==0L,"cycle "+n+": host bytes leaked");
                    require(vramBytes.get()==0L,"cycle "+n+": VRAM bytes leaked");
                    require(!lease.isOpen(),"cycle "+n+": lease remains open");
                    require(KAIModelResidencyManager.ownerLeaseReleased(key),"cycle "+n+": lease lock remains held");
                    require(KAIModelResidencyManager.find(key).isEmpty(),"cycle "+n+": owner remains resident");
                    require(!KAIModelRuntimeRegistry.registered(key.id()),"cycle "+n+": registry entry leaked");
                    require(KAIModelResidencyManager.listOwnedByNode().isEmpty(),"cycle "+n+": residual owners remain");
                }
                System.out.println("[KAI-KOKORO-TRANSIENT-CLEANUP-CERT] cycle="+n+
                        " stage=RELEASED hostReleased=true vramReleased=true ownerAbsent=true reloadReady=true");
            }
            System.out.println("[KAI-KOKORO-TRANSIENT-CLEANUP-CERT] PASS V6.41.0 cycles="+cycles+
                    " sequence=LOAD->USE->ACTIVE_ZERO->FULL_EVICTION->LEASE_RELEASE->RELOAD");
        }finally{
            if(runtime!=null)runtime.close();
            restore("kai.home",oldHome);restore("kai.instance.id",oldInstance);restore("kai.node.id",oldNode);
            restore("kai.kokoro.eviction.cert.samples",oldSamples);
            deleteTree(home);
        }
    }

    private static void require(boolean ok,String message){if(!ok)throw new AssertionError(message);}
    private static void restore(String k,String v){if(v==null)System.clearProperty(k);else System.setProperty(k,v);}
    private static void deleteTree(Path root){
        if(root==null||!Files.exists(root))return;
        try(var s=Files.walk(root)){s.sorted(Comparator.reverseOrder()).forEach(p->{try{Files.deleteIfExists(p);}catch(Exception ignored){}});}catch(Exception ignored){}
    }
}
