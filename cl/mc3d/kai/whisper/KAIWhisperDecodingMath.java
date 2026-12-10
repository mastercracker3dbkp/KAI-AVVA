package cl.mc3d.kai.whisper;

import java.util.Random;
import java.util.Set;
import java.util.zip.Deflater;

/** Model-independent pieces of Whisper decoding: filtering, greedy/temperature selection and scoring. */
public final class KAIWhisperDecodingMath {
    private KAIWhisperDecodingMath() {}

    public static int argmax(float[] logits) {
        if (logits.length == 0) throw new IllegalArgumentException("empty logits");
        int best = 0;
        for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    public static int sample(float[] logits, double temperature, Random random) {
        if (!(temperature > 0.0)) return argmax(logits);
        float max = -Float.MAX_VALUE;
        for (float v : logits) if (v > max) max = v;
        double sum = 0.0;
        double[] p = new double[logits.length];
        for (int i = 0; i < logits.length; i++) { p[i] = Math.exp((logits[i] - max) / temperature); sum += p[i]; }
        double target = random.nextDouble() * sum;
        double acc = 0.0;
        for (int i = 0; i < p.length; i++) { acc += p[i]; if (acc >= target) return i; }
        return p.length - 1;
    }

    public static void suppress(float[] logits, Set<Integer> tokenIds) {
        if (tokenIds == null) return;
        for (int id : tokenIds) if (id >= 0 && id < logits.length) logits[id] = Float.NEGATIVE_INFINITY;
    }

    /** Applies the monotonic timestamp floor used by Whisper once timestamp tokens begin. */
    public static void suppressTimestampBefore(float[] logits, int timestampBegin, int minimumTimestampToken) {
        int end = Math.min(logits.length, Math.max(timestampBegin, minimumTimestampToken));
        for (int i = timestampBegin; i < end; i++) logits[i] = Float.NEGATIVE_INFINITY;
    }

    /** Equivalent metric used for Whisper's repetition fallback diagnostics. */
    public static double compressionRatio(String text) {
        if (text == null || text.isEmpty()) return 0.0;
        byte[] src = text.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        Deflater d = new Deflater(9);
        d.setInput(src); d.finish();
        byte[] out = new byte[Math.max(64, src.length * 2 + 32)];
        int compressed = d.deflate(out); d.end();
        return compressed == 0 ? 0.0 : (double) src.length / compressed;
    }
}
