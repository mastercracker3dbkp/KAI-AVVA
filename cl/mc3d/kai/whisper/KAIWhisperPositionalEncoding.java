package cl.mc3d.kai.whisper;

/** Whisper encoder sinusoidal positional embedding. */
public final class KAIWhisperPositionalEncoding {
    private KAIWhisperPositionalEncoding() {}

    public static float[][] sinusoids(int length, int channels) {
        return sinusoids(length, channels, 10_000.0);
    }

    public static float[][] sinusoids(int length, int channels, double maxTimescale) {
        if (channels <= 0 || (channels & 1) != 0) throw new IllegalArgumentException("channels must be positive/even");
        int half = channels / 2;
        double increment = Math.log(maxTimescale) / (half - 1.0);
        float[][] out = new float[length][channels];
        for (int t = 0; t < length; t++) {
            for (int i = 0; i < half; i++) {
                double invScale = Math.exp(-increment * i);
                double v = t * invScale;
                out[t][i] = (float) Math.sin(v);
                out[t][i + half] = (float) Math.cos(v);
            }
        }
        return out;
    }
}
