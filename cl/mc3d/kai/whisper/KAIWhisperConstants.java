package cl.mc3d.kai.whisper;

/** OpenAI Whisper audio constants mirrored by the KAI reference frontend. */
public final class KAIWhisperConstants {
    public static final int SAMPLE_RATE = 16_000;
    public static final int N_FFT = 400;
    public static final int HOP_LENGTH = 160;
    public static final int CHUNK_SECONDS = 30;
    public static final int N_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS;       // 480000
    public static final int N_FRAMES = N_SAMPLES / HOP_LENGTH;            // 3000
    public static final int N_AUDIO_TOKEN_SAMPLES = HOP_LENGTH * 2;       // 320
    public static final int FRAMES_PER_SECOND = SAMPLE_RATE / HOP_LENGTH; // 100
    public static final int TOKENS_PER_SECOND = SAMPLE_RATE / N_AUDIO_TOKEN_SAMPLES; // 50
    public static final int[] SUPPORTED_MELS = {80, 128};

    private KAIWhisperConstants() {}

    public static boolean isSupportedMels(int nMels) {
        return nMels == 80 || nMels == 128;
    }
}
