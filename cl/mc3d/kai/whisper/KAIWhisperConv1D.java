package cl.mc3d.kai.whisper;

/** CPU-reference Conv1D for Whisper's two audio encoder stem convolutions. */
public final class KAIWhisperConv1D {
    private KAIWhisperConv1D() {}

    /** input [inChannels][time], weight [outChannels][inChannels][kernel]. */
    public static float[][] forward(float[][] input, float[][][] weight, float[] bias,
                                    int stride, int padding) {
        if (stride <= 0 || padding < 0) throw new IllegalArgumentException();
        int inChannels = input.length;
        int inTime = inChannels == 0 ? 0 : input[0].length;
        int outChannels = weight.length;
        int kernel = outChannels == 0 || inChannels == 0 ? 0 : weight[0][0].length;
        int outTime = (inTime + 2 * padding - kernel) / stride + 1;
        if (outTime < 0) outTime = 0;
        float[][] out = new float[outChannels][outTime];
        for (int oc = 0; oc < outChannels; oc++) {
            if (weight[oc].length != inChannels) throw new IllegalArgumentException("weight inChannels");
            for (int t = 0; t < outTime; t++) {
                double sum = bias == null ? 0.0 : bias[oc];
                int start = t * stride - padding;
                for (int ic = 0; ic < inChannels; ic++) {
                    if (input[ic].length != inTime || weight[oc][ic].length != kernel) throw new IllegalArgumentException("ragged tensor");
                    for (int k = 0; k < kernel; k++) {
                        int src = start + k;
                        if (src >= 0 && src < inTime) sum += input[ic][src] * weight[oc][ic][k];
                    }
                }
                out[oc][t] = (float) sum;
            }
        }
        return out;
    }

    public static void geluInPlace(float[][] x) {
        for (float[] channel : x) {
            for (int i = 0; i < channel.length; i++) channel[i] = KAIWhisperTensorMath.gelu(channel[i]);
        }
    }
}
