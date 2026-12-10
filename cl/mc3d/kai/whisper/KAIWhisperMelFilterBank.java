package cl.mc3d.kai.whisper;

/**
 * Algorithmic equivalent of librosa.filters.mel(..., htk=false, norm="slaney")
 * used to generate OpenAI Whisper's mel_80 and mel_128 filter assets.
 */
public final class KAIWhisperMelFilterBank {
    private static final double F_SP = 200.0 / 3.0;
    private static final double MIN_LOG_HZ = 1000.0;
    private static final double MIN_LOG_MEL = MIN_LOG_HZ / F_SP;
    private static final double LOGSTEP = Math.log(6.4) / 27.0;

    private KAIWhisperMelFilterBank() {}

    public static float[][] create(int sampleRate, int nFft, int nMels) {
        if (!KAIWhisperConstants.isSupportedMels(nMels)) {
            throw new IllegalArgumentException("Whisper supports nMels=80 or 128, got " + nMels);
        }
        int bins = nFft / 2 + 1;
        double[] fftFreq = new double[bins];
        for (int k = 0; k < bins; k++) fftFreq[k] = (double) k * sampleRate / nFft;

        double fmin = 0.0;
        double fmax = sampleRate / 2.0;
        double minMel = hzToMel(fmin);
        double maxMel = hzToMel(fmax);
        double[] melFreq = new double[nMels + 2];
        for (int i = 0; i < melFreq.length; i++) {
            double mel = minMel + (maxMel - minMel) * i / (melFreq.length - 1.0);
            melFreq[i] = melToHz(mel);
        }

        float[][] weights = new float[nMels][bins];
        for (int m = 0; m < nMels; m++) {
            double lowerDen = melFreq[m + 1] - melFreq[m];
            double upperDen = melFreq[m + 2] - melFreq[m + 1];
            double enorm = 2.0 / (melFreq[m + 2] - melFreq[m]); // Slaney area normalization
            for (int k = 0; k < bins; k++) {
                double lower = (fftFreq[k] - melFreq[m]) / lowerDen;
                double upper = (melFreq[m + 2] - fftFreq[k]) / upperDen;
                double triangular = Math.max(0.0, Math.min(lower, upper));
                weights[m][k] = (float) (triangular * enorm);
            }
        }
        return weights;
    }

    static double hzToMel(double hz) {
        if (hz < MIN_LOG_HZ) return hz / F_SP;
        return MIN_LOG_MEL + Math.log(hz / MIN_LOG_HZ) / LOGSTEP;
    }

    static double melToHz(double mel) {
        if (mel < MIN_LOG_MEL) return F_SP * mel;
        return MIN_LOG_HZ * Math.exp(LOGSTEP * (mel - MIN_LOG_MEL));
    }
}
