package cl.mc3d.kai.kokoro;

/** Structural tests for V6.32.0 SineGen interpolation geometry and audio diagnostics. */
public final class KAIKokoroSourceParitySelfTest {
    private KAIKokoroSourceParitySelfTest() {}

    public static void main(String[] args) {
        float[][] x={{0f},{1f},{2f},{3f}};
        float[][] down=KAIKokoroModel.linearInterpolateTime(x,2);
        near(down[0][0],0.5f,1e-6f,"down[0]");
        near(down[1][0],2.5f,1e-6f,"down[1]");

        float[][] up=KAIKokoroModel.linearInterpolateTime(x,8);
        near(up[0][0],0f,1e-6f,"up[0]");
        near(up[1][0],0.25f,1e-6f,"up[1]");
        near(up[6][0],2.75f,1e-6f,"up[6]");
        near(up[7][0],3f,1e-6f,"up[7]");

        float[] wave=new float[600];
        for(int i=0;i<wave.length;i++)wave[i]=(float)(0.4*Math.sin(2*Math.PI*440*i/KAIKokoroModel.SAMPLE_RATE));
        float[] round=KAIKokoroModel.stftRoundTripForTest(wave,20,5);
        if(round.length!=wave.length)throw new AssertionError("STFT roundtrip length expected="+wave.length+" actual="+round.length);
        float maxAbs=0;
        for(int i=0;i<wave.length;i++)maxAbs=Math.max(maxAbs,Math.abs(wave[i]-round[i]));
        if(maxAbs>1e-5f)throw new AssertionError("STFT roundtrip maxAbs="+maxAbs);

        KAIKokoroAudio.Stats stats=KAIKokoroAudio.analyze(new float[]{0f,.5f,1.2f,-1.1f,Float.NaN});
        if(stats.samples()!=5||stats.overOne()!=2||stats.nonFinite()!=1)
            throw new AssertionError("audio stats mismatch: "+stats.describe());
        if(stats.peak()<1.19f||stats.peak()>1.21f)
            throw new AssertionError("audio peak mismatch: "+stats.peak());

        System.out.println("KAIKokoroSourceParitySelfTest PASS interpolate=PYTORCH_ALIGN_CORNERS_FALSE stftRoundTripMaxAbs="+maxAbs+" audioDiagnostics=PASS");
    }

    private static void near(float actual,float expected,float eps,String name){
        if(Math.abs(actual-expected)>eps)throw new AssertionError(name+" expected="+expected+" actual="+actual);
    }
}
