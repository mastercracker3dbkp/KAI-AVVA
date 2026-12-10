package cl.mc3d.kai.whisper;

/** Whisper log-Mel projection and dynamic-range normalization. */
public final class KAIWhisperLogMel {
    private KAIWhisperLogMel() {}

    public static float[][] compute(float[] audio16k, int nMels) {
        float[][] filters = KAIWhisperMelFilterBank.create(
                KAIWhisperConstants.SAMPLE_RATE,
                KAIWhisperConstants.N_FFT,
                nMels);
        return compute(audio16k, filters);
    }

    /** Uses the exact Mel filter matrix embedded in a whisper.cpp ggml model. */
    public static float[][] compute(float[] audio16k, float[][] filters) {
        if (filters == null || filters.length == 0) throw new IllegalArgumentException("filters");
        int nMels = filters.length;
        KAIWhisperStft stft = new KAIWhisperStft();
        float[][] power = stft.powerSpectrogram(audio16k);
        if (filters[0].length != power.length) {
            throw new IllegalArgumentException("Mel filter bins=" + filters[0].length + " STFT bins=" + power.length);
        }
        int frames = power.length == 0 ? 0 : power[0].length;
        float[][] logMel = new float[nMels][frames];
        float globalMax = -Float.MAX_VALUE;

        for (int m = 0; m < nMels; m++) {
            for (int t = 0; t < frames; t++) {
                double sum = 0.0;
                for (int k = 0; k < power.length; k++) {
                    sum += filters[m][k] * power[k][t];
                }
                float log = (float) Math.log10(Math.max(1.0e-10, sum));
                logMel[m][t] = log;
                if (log > globalMax) globalMax = log;
            }
        }

        if (frames == 0) return logMel;
        float floor = globalMax - 8.0f;
        for (int m = 0; m < nMels; m++) {
            for (int t = 0; t < frames; t++) {
                float v = Math.max(logMel[m][t], floor);
                logMel[m][t] = (v + 4.0f) / 4.0f;
            }
        }
        return logMel;
    }
}
