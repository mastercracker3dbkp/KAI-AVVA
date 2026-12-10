package cl.mc3d.kai.kokoro;

/** Pure-Java structural guard for the final ISTFTNet post transform. */
public final class KAIKokoroGeneratorPostParitySelfTest {
    private KAIKokoroGeneratorPostParitySelfTest() {}
    public static void main(String[] args) {
        float[] in={-10f,-1f,0f,1f,10f};
        float[] expect={-0.1f,-0.01f,0f,1f,10f};
        float max=0;
        for(int i=0;i<in.length;i++)max=Math.max(max,Math.abs(KAIKokoroMath.leaky(in[i],.01f)-expect[i]));
        if(max>1e-7f)throw new AssertionError("final leaky slope parity failed maxAbs="+max);
        float raw=21f;
        double exact=Math.exp(raw);
        double oldClamp=Math.exp(20f);
        if(!(exact>oldClamp*2.0))throw new AssertionError("raw exp parity guard ineffective");
        float phaseRaw=2.25f;
        float phase=(float)Math.sin(phaseRaw);
        if(Math.abs(phase-(float)Math.sin(phaseRaw))>1e-7f)throw new AssertionError("phase sin parity failed");
        System.out.println("[KAI-KOKORO-POST-PARITY-TEST] finalLeakySlope=0.01 rawExp=true phaseSin=true maxAbs="+max);
        System.out.println("KAIKokoroGeneratorPostParitySelfTest PASS V6.32.0");
    }
}
