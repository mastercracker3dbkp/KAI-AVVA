package cl.mc3d.kai.whisper;

/** Windowed-sinc mono float32 resampler for normalizing arbitrary capture rates to 16 kHz. */
public final class KAIWhisperResampler {
    private static final int DEFAULT_RADIUS = 20;
    private static final double CUTOFF_GUARD = 0.95;

    private KAIWhisperResampler() {}

    public static float[] resample(float[] input, double inputRate, double outputRate) {
        return resample(input, inputRate, outputRate, DEFAULT_RADIUS);
    }

    public static float[] resample(float[] input, double inputRate, double outputRate, int radius) {
        if (input == null) throw new NullPointerException("input");
        if (!(inputRate > 0.0) || !(outputRate > 0.0)) throw new IllegalArgumentException("sample rate");
        if (radius < 4) throw new IllegalArgumentException("radius");
        if (input.length == 0) return new float[0];
        if (Math.abs(inputRate - outputRate) < 1e-9) return input.clone();

        int outputLength = Math.max(1, (int) Math.round(input.length * outputRate / inputRate));
        float[] output = new float[outputLength];
        double step = inputRate / outputRate;
        // cycles/input-sample; anti-alias when downsampling.
        double cutoff = 0.5 * Math.min(1.0, outputRate / inputRate) * CUTOFF_GUARD;

        for (int out = 0; out < outputLength; out++) {
            double position = out * step;
            int center = (int) Math.floor(position);
            double sum = 0.0;
            double norm = 0.0;
            int first = center - radius + 1;
            int last = center + radius;
            for (int i = first; i <= last; i++) {
                if (i < 0 || i >= input.length) continue;
                double d = position - i;
                double ad = Math.abs(d);
                if (ad >= radius) continue;
                double window = 0.5 + 0.5 * Math.cos(Math.PI * d / radius); // centered Hann
                double x = 2.0 * cutoff * d;
                double sinc = Math.abs(x) < 1e-12 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
                double w = (2.0 * cutoff) * sinc * window;
                sum += input[i] * w;
                norm += w;
            }
            output[out] = (float) (Math.abs(norm) > 1e-15 ? sum / norm : 0.0);
        }
        return output;
    }
}
