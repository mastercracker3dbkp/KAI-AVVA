package cl.mc3d.kai.whisper;

/** Lazy linear algebra directly over mapped F32/F16/Q4_2 Whisper tensors. */
public final class KAIWhisperGGMLMath {
    private KAIWhisperGGMLMath() {}

    /** Weight must be GGML [in,out] i.e. rows()=out, ne[0]=in. */
    public static float[] linear(float[] x, KAIWhisperTensor weight, KAIWhisperTensor bias) {
        int in = weight.contiguousElements();
        int out = Math.toIntExact(weight.rows());
        if (x.length != in) throw new IllegalArgumentException("linear input="+x.length+" weight.in="+in+" tensor="+weight.name);
        float[] b = bias == null ? null : bias.readAllF32();
        if (b != null && b.length != out) throw new IllegalArgumentException("bias shape tensor="+bias.name);
        float[] y = new float[out];
        for (int o=0;o<out;o++) y[o] = weight.dotRow(o,x) + (b==null?0f:b[o]);
        return y;
    }

    public static float[][] linear(float[][] x, KAIWhisperTensor weight, KAIWhisperTensor bias) {
        float[][] y = new float[x.length][];
        for (int i=0;i<x.length;i++) y[i]=linear(x[i],weight,bias);
        return y;
    }

    /** Materializes a Whisper conv weight stored as GGML ne=[kernel,in,out]. */
    public static float[][][] convWeight(KAIWhisperTensor weight) {
        if (weight.ne.length != 3) throw new IllegalArgumentException("Conv weight must be 3D: "+weight);
        int kernel=weight.ne[0], in=weight.ne[1], out=weight.ne[2];
        float[] flat=weight.readAllF32();
        float[][][] w=new float[out][in][kernel];
        int p=0;
        for(int oc=0;oc<out;oc++) for(int ic=0;ic<in;ic++) for(int k=0;k<kernel;k++) w[oc][ic][k]=flat[p++];
        return w;
    }

    public static float[] vector(KAIWhisperTensor t) { return t==null?null:t.readAllF32(); }
}
