package cl.mc3d.kai.whisper;

import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;

/** JavaSound/Phoenix audio file decoder to mono float32, preserving source sample rate. */
public final class KAIWhisperAudioReader {
    private KAIWhisperAudioReader() {}

    public static final class AudioData {
        public final float[] mono;
        public final float sampleRate;
        public final int sourceChannels;
        public final int sourceBits;
        public final AudioFormat sourceFormat;

        AudioData(float[] mono, AudioFormat sourceFormat) {
            this.mono = mono;
            this.sampleRate = sourceFormat.getSampleRate();
            this.sourceChannels = sourceFormat.getChannels();
            this.sourceBits = sourceFormat.getSampleSizeInBits();
            this.sourceFormat = sourceFormat;
        }
    }

    /** Lightweight metadata probe used by long-form segmentation. */
    public static final class AudioInfo {
        public final float sampleRate;
        public final int sourceChannels;
        public final int sourceBits;
        public final AudioFormat sourceFormat;
        public final long frameLength;
        public final double durationSeconds;

        AudioInfo(AudioFormat sourceFormat, long frameLength) {
            this.sourceFormat = sourceFormat;
            this.sampleRate = sourceFormat.getSampleRate();
            this.sourceChannels = sourceFormat.getChannels();
            this.sourceBits = sourceFormat.getSampleSizeInBits();
            this.frameLength = frameLength;
            double frameRate = sourceFormat.getFrameRate() > 0 ? sourceFormat.getFrameRate() : sourceFormat.getSampleRate();
            this.durationSeconds = frameLength >= 0 && frameRate > 0 ? frameLength / frameRate : Double.NaN;
        }
    }

    public static AudioInfo probe(File file) throws Exception {
        if (file == null || !file.isFile()) throw new IOException("Audio file not found: " + file);
        try (AudioInputStream original = AudioSystem.getAudioInputStream(file)) {
            AudioInputStream pcm = ensurePcm(original);
            boolean sameStream = pcm == original;
            try {
                return new AudioInfo(pcm.getFormat(), pcm.getFrameLength());
            } finally {
                if (!sameStream) pcm.close();
            }
        }
    }

    public static AudioData readMonoFloat(File file) throws Exception {
        if (file == null || !file.isFile()) throw new IOException("Audio file not found: " + file);
        try (AudioInputStream original = AudioSystem.getAudioInputStream(file)) {
            AudioInputStream pcm = ensurePcm(original);
            boolean sameStream = pcm == original;
            try {
                AudioFormat format = pcm.getFormat();
                byte[] bytes = readAll(pcm);
                float[] mono = decodeAndDownmix(bytes, format);
                return new AudioData(mono, format);
            } finally {
                if (!sameStream) pcm.close();
            }
        }
    }

    /**
     * Reads only the requested temporal range from the source stream. This keeps
     * long WAV transcription bounded to one Whisper window instead of loading
     * the whole recording into heap. The range is expressed in source time.
     */
    public static AudioData readMonoFloatRange(File file, double startSeconds, double durationSeconds) throws Exception {
        if (file == null || !file.isFile()) throw new IOException("Audio file not found: " + file);
        if (!(startSeconds >= 0.0) || !(durationSeconds > 0.0)) {
            throw new IllegalArgumentException("Invalid audio range start=" + startSeconds + " duration=" + durationSeconds);
        }
        try (AudioInputStream original = AudioSystem.getAudioInputStream(file)) {
            AudioInputStream pcm = ensurePcm(original);
            boolean sameStream = pcm == original;
            try {
                AudioFormat format = pcm.getFormat();
                int frameSize = format.getFrameSize();
                if (frameSize <= 0) throw new IllegalArgumentException("Invalid frameSize: " + frameSize);
                double frameRate = format.getFrameRate() > 0 ? format.getFrameRate() : format.getSampleRate();
                if (!(frameRate > 0.0)) throw new IllegalArgumentException("Invalid frameRate: " + frameRate);

                long startFrame = Math.max(0L, (long) Math.floor(startSeconds * frameRate + 1e-9));
                long requestedFrames = Math.max(1L, (long) Math.ceil(durationSeconds * frameRate - 1e-9));
                long knownFrames = pcm.getFrameLength();
                if (knownFrames >= 0) {
                    if (startFrame >= knownFrames) return new AudioData(new float[0], format);
                    requestedFrames = Math.min(requestedFrames, knownFrames - startFrame);
                }

                skipFully(pcm, Math.multiplyExact(startFrame, (long) frameSize));
                byte[] bytes = readAtMost(pcm, Math.multiplyExact(requestedFrames, (long) frameSize));
                return new AudioData(decodeAndDownmix(bytes, format), format);
            } finally {
                if (!sameStream) pcm.close();
            }
        }
    }

    private static AudioInputStream ensurePcm(AudioInputStream input) {
        AudioFormat f = input.getFormat();
        AudioFormat.Encoding e = f.getEncoding();
        if (AudioFormat.Encoding.PCM_SIGNED.equals(e)
                || AudioFormat.Encoding.PCM_UNSIGNED.equals(e)
                || AudioFormat.Encoding.PCM_FLOAT.equals(e)) {
            return input;
        }
        int channels = Math.max(1, f.getChannels());
        AudioFormat target = new AudioFormat(AudioFormat.Encoding.PCM_SIGNED,
                f.getSampleRate(), 16, channels, channels * 2, f.getSampleRate(), false);
        if (!AudioSystem.isConversionSupported(target, f)) {
            throw new IllegalArgumentException("No JavaSound PCM conversion from " + f);
        }
        return AudioSystem.getAudioInputStream(target, input);
    }

    private static byte[] readAll(AudioInputStream input) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(256 * 1024);
        byte[] buffer = new byte[32 * 1024];
        for (int n; (n = input.read(buffer)) >= 0;) {
            if (n > 0) out.write(buffer, 0, n);
        }
        return out.toByteArray();
    }

    private static byte[] readAtMost(AudioInputStream input, long maxBytes) throws IOException {
        if (maxBytes <= 0) return new byte[0];
        int initial = (int) Math.min(maxBytes, 1024L * 1024L);
        ByteArrayOutputStream out = new ByteArrayOutputStream(Math.max(1024, initial));
        byte[] buffer = new byte[32 * 1024];
        long remaining = maxBytes;
        while (remaining > 0) {
            int request = (int) Math.min(buffer.length, remaining);
            int n = input.read(buffer, 0, request);
            if (n < 0) break;
            if (n == 0) continue;
            out.write(buffer, 0, n);
            remaining -= n;
        }
        return out.toByteArray();
    }

    private static void skipFully(AudioInputStream input, long bytes) throws IOException {
        long remaining = bytes;
        byte[] discard = new byte[32 * 1024];
        while (remaining > 0) {
            long skipped = input.skip(remaining);
            if (skipped > 0) {
                remaining -= skipped;
                continue;
            }
            int n = input.read(discard, 0, (int) Math.min(discard.length, remaining));
            if (n < 0) break;
            remaining -= n;
        }
    }

    private static float[] decodeAndDownmix(byte[] bytes, AudioFormat f) {
        int channels = f.getChannels();
        int bits = f.getSampleSizeInBits();
        if (channels < 1) throw new IllegalArgumentException("Invalid channels: " + channels);
        int bytesPerSample = (bits + 7) / 8;
        int frameSize = f.getFrameSize() > 0 ? f.getFrameSize() : bytesPerSample * channels;
        if (frameSize <= 0 || bytes.length < frameSize) return new float[0];
        int frames = bytes.length / frameSize;
        float[] mono = new float[frames];
        boolean signed = AudioFormat.Encoding.PCM_SIGNED.equals(f.getEncoding());
        boolean unsigned = AudioFormat.Encoding.PCM_UNSIGNED.equals(f.getEncoding());
        boolean pcmFloat = AudioFormat.Encoding.PCM_FLOAT.equals(f.getEncoding());
        if (!signed && !unsigned && !pcmFloat) throw new IllegalArgumentException("Unsupported encoding: " + f.getEncoding());

        for (int frame = 0; frame < frames; frame++) {
            int base = frame * frameSize;
            double sum = 0.0;
            for (int ch = 0; ch < channels; ch++) {
                int off = base + ch * bytesPerSample;
                sum += decodeSample(bytes, off, bits, f.isBigEndian(), signed, pcmFloat);
            }
            double v = sum / channels;
            mono[frame] = (float) Math.max(-1.0, Math.min(1.0, v));
        }
        return mono;
    }

    private static double decodeSample(byte[] b, int off, int bits, boolean bigEndian,
                                       boolean signed, boolean pcmFloat) {
        int bytes = (bits + 7) / 8;
        if (pcmFloat) {
            if (bits == 32) {
                int raw = (int) readUnsigned(b, off, bytes, bigEndian);
                return Float.intBitsToFloat(raw);
            }
            if (bits == 64) {
                long raw = readUnsigned(b, off, bytes, bigEndian);
                return Double.longBitsToDouble(raw);
            }
            throw new IllegalArgumentException("PCM_FLOAT bits=" + bits);
        }
        if (bits != 8 && bits != 16 && bits != 24 && bits != 32) {
            throw new IllegalArgumentException("PCM bits=" + bits);
        }
        long raw = readUnsigned(b, off, bytes, bigEndian);
        long midpoint = 1L << (bits - 1);
        long value;
        if (signed) {
            long full = 1L << bits;
            value = (raw & midpoint) != 0 ? raw - full : raw;
        } else {
            value = raw - midpoint;
        }
        return value / (double) midpoint;
    }

    private static long readUnsigned(byte[] b, int off, int bytes, boolean bigEndian) {
        long v = 0L;
        if (bigEndian) {
            for (int i = 0; i < bytes; i++) v = (v << 8) | (b[off + i] & 0xffL);
        } else {
            for (int i = bytes - 1; i >= 0; i--) v = (v << 8) | (b[off + i] & 0xffL);
        }
        return v;
    }
}
