package cl.mc3d.kai.kokoro;

/** Dependency-light contract checks for V6.37.0 resident CUDA/liveness integration. */
public final class KAIKokoroCudaResidentContractSelfTest {
    private KAIKokoroCudaResidentContractSelfTest() {}
    public static void main(String[] args) throws Exception {
        boolean cpuOnlyCuda=KAIKokoroMath.withCpuOnly(KAIKokoroMath::cudaRequested);
        if(cpuOnlyCuda) throw new AssertionError("CPU fallback scope must suppress legacy CUDA routing");
        if(!AutoCloseable.class.isAssignableFrom(KAIKokoroModel.class)) throw new AssertionError("KAIKokoroModel must be closeable");
        KAIKokoroModel.class.getMethod("residentCudaRequested");
        KAIKokoroModel.class.getMethod("residentCudaStatus");
        KAIKokoroModel.class.getMethod("close");
        if(!RuntimeException.class.isAssignableFrom(KAIKokoroCudaResidentGraph.CudaFailure.class)) throw new AssertionError("CUDA failure must propagate as runtime attempt failure");
        if(!KAIKokoroCudaResidentGraph.BACKEND.contains("V6.37.0")) throw new AssertionError("Unexpected resident backend version: "+KAIKokoroCudaResidentGraph.BACKEND);

        Class<?> session=Class.forName("cl.mc3d.phoenix.gpu.cuda.PhoenixCudaKokoroSession");
        Class<?> buffer=Class.forName("cl.mc3d.phoenix.gpu.cuda.PhoenixCudaBuffer");
        session.getMethod("beginRequest",String.class);
        session.getMethod("acquireActivation",String.class,int.class);
        session.getMethod("releaseActivation",String.class);
        session.getMethod("releaseAllActivations");
        session.getMethod("trimFreeActivations",long.class);
        session.getMethod("endRequest",String.class);
        session.getMethod("pooledResidentBytes");
        session.getMethod("liveActivations");
        session.getMethod("pooledBuffers");
        session.getMethod("copyDeviceToDeviceNoSync",buffer,int.class,buffer,int.class,int.class);
        session.getMethod("selfAttentionNoSync",buffer,buffer,buffer,buffer,buffer,int.class,int.class,int.class);

        System.out.println("KAIKokoroCudaResidentContractSelfTest PASS backend="+KAIKokoroCudaResidentGraph.BACKEND+
                " engineLivenessApi=V6.46.0+ cpuFallbackScope=true modelClose=true");
    }
}
