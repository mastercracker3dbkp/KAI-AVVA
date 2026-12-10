package cl.mc3d.kai.whisper;

import java.io.File;
import java.util.Locale;

/** End-to-end KAI Whisper acoustic frontend: audio file -> mono F32 -> 16k -> log-Mel. */
public final class KAIWhisperFrontend {
    private KAIWhisperFrontend() {}

    public static final class Result {
        public final File source;
        public final float sourceRate;
        public final int sourceChannels;
        public final int sourceBits;
        public final float[] audio16k;
        public final float[][] logMel;
        public final int nMels;
        public final long readNanos;
        public final long resampleNanos;
        public final long melNanos;

        Result(File source, KAIWhisperAudioReader.AudioData input,
               float[] audio16k, float[][] logMel, int nMels,
               long readNanos, long resampleNanos, long melNanos) {
            this.source = source;
            this.sourceRate = input.sampleRate;
            this.sourceChannels = input.sourceChannels;
            this.sourceBits = input.sourceBits;
            this.audio16k = audio16k;
            this.logMel = logMel;
            this.nMels = nMels;
            this.readNanos = readNanos;
            this.resampleNanos = resampleNanos;
            this.melNanos = melNanos;
        }

        public int frames() { return logMel.length == 0 ? 0 : logMel[0].length; }
        public double durationSeconds() { return audio16k.length / (double) KAIWhisperConstants.SAMPLE_RATE; }
        public double totalMs() { return (readNanos + resampleNanos + melNanos) / 1_000_000.0; }
        public String summary() {
            return String.format(Locale.ROOT,
                    "source=%dHz/%dch/%dbit normalized=%dHz samples=%d duration=%.3fs mel=%dx%d read=%.3fms resample=%.3fms logmel=%.3fms total=%.3fms",
                    Math.round(sourceRate), sourceChannels, sourceBits,
                    KAIWhisperConstants.SAMPLE_RATE, audio16k.length, durationSeconds(),
                    nMels, frames(), readNanos / 1e6, resampleNanos / 1e6, melNanos / 1e6, totalMs());
        }
    }

    public static Result process(File file, KAIWhisperModel model) throws Exception {
        if (model == null) throw new NullPointerException("model");
        long t0 = System.nanoTime();
        KAIWhisperAudioReader.AudioData input = KAIWhisperAudioReader.readMonoFloat(file);
        long t1 = System.nanoTime();
        float[] audio16k = Math.abs(input.sampleRate - KAIWhisperConstants.SAMPLE_RATE) < 0.01
                ? input.mono.clone()
                : KAIWhisperResampler.resample(input.mono, input.sampleRate, KAIWhisperConstants.SAMPLE_RATE);
        long t2 = System.nanoTime();
        float[][] mel = KAIWhisperLogMel.compute(audio16k, modelFilters(model));
        long t3 = System.nanoTime();
        return new Result(file, input, audio16k, mel, model.filterMels, t1 - t0, t2 - t1, t3 - t2);
    }


    /**
     * Whisper transcription window: preserve the original normalized audio for
     * diagnostics, but compute the model features from an exact 30 s window.
     * Short recordings are right-padded with PCM silence before STFT/Log-Mel;
     * long recordings are trimmed to the first 30 s (segmentation comes later).
     */
    public static Result processTranscriptionWindow(File file, KAIWhisperModel model) throws Exception {
        return processTranscriptionWindow(file, model, 0.0, KAIWhisperConstants.CHUNK_SECONDS);
    }

    /**
     * Long-form transcription window. Only the requested source range is read,
     * then it is normalized to 16 kHz and right-padded to the exact 30 s
     * Whisper acoustic window before STFT/Log-Mel.
     */
    public static Result processTranscriptionWindow(File file, KAIWhisperModel model,
                                                    double startSeconds, double durationSeconds) throws Exception {
        if (model == null) throw new NullPointerException("model");
        if (!(startSeconds >= 0.0) || !(durationSeconds > 0.0)
                || durationSeconds > KAIWhisperConstants.CHUNK_SECONDS + 1e-9) {
            throw new IllegalArgumentException("Invalid Whisper window start=" + startSeconds
                    + " duration=" + durationSeconds);
        }
        long t0 = System.nanoTime();
        KAIWhisperAudioReader.AudioData input = KAIWhisperAudioReader.readMonoFloatRange(file, startSeconds, durationSeconds);
        long t1 = System.nanoTime();
        float[] audio16k = Math.abs(input.sampleRate - KAIWhisperConstants.SAMPLE_RATE) < 0.01
                ? input.mono.clone()
                : KAIWhisperResampler.resample(input.mono, input.sampleRate, KAIWhisperConstants.SAMPLE_RATE);
        long t2 = System.nanoTime();

        float[] window = new float[KAIWhisperConstants.N_SAMPLES];
        System.arraycopy(audio16k, 0, window, 0, Math.min(audio16k.length, window.length));
        float[][] filters = modelFilters(model);
        float[][] mel = KAIWhisperLogMel.compute(window, filters);
        long t3 = System.nanoTime();
        return new Result(file, input, audio16k, mel, model.filterMels, t1 - t0, t2 - t1, t3 - t2);
    }

    private static float[][] modelFilters(KAIWhisperModel model) {
        float[][] filters = new float[model.filterMels][model.filterFft];
        for (int m = 0; m < model.filterMels; m++) {
            System.arraycopy(model.melFilters, m * model.filterFft, filters[m], 0, model.filterFft);
        }
        return filters;
    }

    public static Result process(File file, int nMels) throws Exception {
        if (!KAIWhisperConstants.isSupportedMels(nMels)) throw new IllegalArgumentException("nMels must be 80 or 128");
        long t0 = System.nanoTime();
        KAIWhisperAudioReader.AudioData input = KAIWhisperAudioReader.readMonoFloat(file);
        long t1 = System.nanoTime();
        float[] audio16k = Math.abs(input.sampleRate - KAIWhisperConstants.SAMPLE_RATE) < 0.01
                ? input.mono.clone()
                : KAIWhisperResampler.resample(input.mono, input.sampleRate, KAIWhisperConstants.SAMPLE_RATE);
        long t2 = System.nanoTime();
        float[][] mel = KAIWhisperLogMel.compute(audio16k, nMels);
        long t3 = System.nanoTime();
        return new Result(file, input, audio16k, mel, nMels, t1 - t0, t2 - t1, t3 - t2);
    }
}
