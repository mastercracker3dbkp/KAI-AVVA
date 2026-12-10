package cl.mc3d.kai.whisper;

/** Whisper-compatible centered STFT: N_FFT=400, hop=160, periodic Hann, reflect padding. */
public final class KAIWhisperStft {
    private final int nFft;
    private final int hop;
    private final float[] hann;
    private final float[] frame;
    private final float[] power;
    private final KAIWhisperFft.Plan fft;

    public KAIWhisperStft() {
        this(KAIWhisperConstants.N_FFT, KAIWhisperConstants.HOP_LENGTH);
    }

    public KAIWhisperStft(int nFft, int hop) {
        if (nFft <= 0 || hop <= 0) throw new IllegalArgumentException();
        this.nFft = nFft;
        this.hop = hop;
        this.hann = periodicHann(nFft);
        this.frame = new float[nFft];
        this.power = new float[nFft / 2 + 1];
        this.fft = new KAIWhisperFft.Plan(nFft);
    }

    /** Returns [frequencyBin][frame], dropping the final frame exactly like Whisper audio.py. */
    public float[][] powerSpectrogram(float[] audio) {
        if (audio == null) throw new NullPointerException("audio");
        if (audio.length == 0) return new float[nFft / 2 + 1][0];
        int pad = nFft / 2;
        int torchFrames = 1 + Math.max(0, (audio.length + 2 * pad - nFft) / hop);
        int frames = Math.max(0, torchFrames - 1); // stft[..., :-1]
        int bins = nFft / 2 + 1;
        float[][] out = new float[bins][frames];

        for (int t = 0; t < frames; t++) {
            int logicalStart = t * hop - pad;
            for (int i = 0; i < nFft; i++) {
                int idx = reflectIndex(logicalStart + i, audio.length);
                frame[i] = audio[idx] * hann[i];
            }
            fft.powerSpectrum(frame, power);
            for (int k = 0; k < bins; k++) out[k][t] = power[k];
        }
        return out;
    }

    public static float[] periodicHann(int n) {
        float[] w = new float[n];
        for (int i = 0; i < n; i++) {
            w[i] = (float) (0.5 - 0.5 * Math.cos(2.0 * Math.PI * i / n));
        }
        return w;
    }

    static int reflectIndex(int index, int length) {
        if (length <= 1) return 0;
        int period = 2 * length - 2;
        int x = index % period;
        if (x < 0) x += period;
        return x < length ? x : period - x;
    }
}
