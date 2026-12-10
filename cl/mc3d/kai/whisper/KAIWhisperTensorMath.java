package cl.mc3d.kai.whisper;

/** Small CPU-reference tensor primitives used to certify future GPU Whisper kernels. */
public final class KAIWhisperTensorMath {
    private KAIWhisperTensorMath() {}

    public static float[][] linear(float[][] x, float[][] weightOutIn, float[] bias) {
        int rows = x.length;
        int in = rows == 0 ? (weightOutIn.length == 0 ? 0 : weightOutIn[0].length) : x[0].length;
        int out = weightOutIn.length;
        float[][] y = new float[rows][out];
        for (int r = 0; r < rows; r++) {
            if (x[r].length != in) throw new IllegalArgumentException("ragged x");
            for (int o = 0; o < out; o++) {
                if (weightOutIn[o].length != in) throw new IllegalArgumentException("weight shape");
                double sum = bias == null ? 0.0 : bias[o];
                for (int i = 0; i < in; i++) sum += x[r][i] * weightOutIn[o][i];
                y[r][o] = (float) sum;
            }
        }
        return y;
    }

    public static float[][] layerNorm(float[][] x, float[] weight, float[] bias, float eps) {
        float[][] y = new float[x.length][];
        for (int r = 0; r < x.length; r++) {
            int n = x[r].length;
            y[r] = new float[n];
            double mean = 0.0;
            for (float v : x[r]) mean += v;
            mean /= n;
            double variance = 0.0;
            for (float v : x[r]) { double d = v - mean; variance += d * d; }
            variance /= n;
            double inv = 1.0 / Math.sqrt(variance + eps);
            for (int i = 0; i < n; i++) {
                double v = (x[r][i] - mean) * inv;
                if (weight != null) v *= weight[i];
                if (bias != null) v += bias[i];
                y[r][i] = (float) v;
            }
        }
        return y;
    }

    public static void addInPlace(float[][] a, float[][] b) {
        if (a.length != b.length) throw new IllegalArgumentException("rows");
        for (int r = 0; r < a.length; r++) {
            if (a[r].length != b[r].length) throw new IllegalArgumentException("cols");
            for (int c = 0; c < a[r].length; c++) a[r][c] += b[r][c];
        }
    }

    public static float gelu(float x) {
        return (float) (0.5 * x * (1.0 + erf(x / Math.sqrt(2.0))));
    }

    public static void geluInPlace(float[][] x) {
        for (float[] row : x) for (int i = 0; i < row.length; i++) row[i] = gelu(row[i]);
    }

    public static void softmaxInPlace(float[] x) {
        float max = -Float.MAX_VALUE;
        for (float v : x) if (v > max) max = v;
        double sum = 0.0;
        for (int i = 0; i < x.length; i++) { x[i] = (float) Math.exp(x[i] - max); sum += x[i]; }
        float inv = (float) (1.0 / sum);
        for (int i = 0; i < x.length; i++) x[i] *= inv;
    }

    public static float[] logSoftmax(float[] logits) {
        float max = -Float.MAX_VALUE;
        for (float v : logits) if (v > max) max = v;
        double sum = 0.0;
        for (float v : logits) sum += Math.exp(v - max);
        double logZ = max + Math.log(sum);
        float[] out = new float[logits.length];
        for (int i = 0; i < logits.length; i++) out[i] = (float) (logits[i] - logZ);
        return out;
    }

    // Numerical Recipes/Abramowitz-Stegun style approximation; max error ~1e-7.
    private static double erf(double x) {
        double sign = x < 0 ? -1.0 : 1.0;
        x = Math.abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * x);
        double a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
        double a4 = -1.453152027, a5 = 1.061405429;
        double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
        return sign * y;
    }
}
