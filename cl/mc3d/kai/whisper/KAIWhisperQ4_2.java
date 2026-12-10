package cl.mc3d.kai.whisper;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Exact CPU reference for historical ggml Q4_2: 16 values per 10-byte block. */
public final class KAIWhisperQ4_2 {
    public static final int QK = 16;
    public static final int BLOCK_BYTES = 10; // fp16 d + 8 packed nibbles
    private KAIWhisperQ4_2() {}

    public static void dequantizeBlock(ByteBuffer src, int byteOffset, float[] dst, int dstOffset) {
        int hb = Short.toUnsignedInt(src.order(ByteOrder.LITTLE_ENDIAN).getShort(byteOffset));
        float d = halfToFloat(hb);
        for (int i = 0; i < 8; i++) {
            int q = src.get(byteOffset + 2 + i) & 0xff;
            dst[dstOffset + 2 * i]     = ((q & 0x0f) - 8) * d;
            dst[dstOffset + 2 * i + 1] = ((q >>> 4) - 8) * d;
        }
    }

    public static void dequantizeRow(ByteBuffer src, long byteOffset, int elements, float[] dst) {
        if (elements % QK != 0 || dst.length < elements) throw new IllegalArgumentException("Q4_2 row shape");
        if (byteOffset > Integer.MAX_VALUE) throw new IllegalArgumentException("offset > 2GiB not supported by ByteBuffer path");
        int p = (int) byteOffset;
        for (int e = 0; e < elements; e += QK, p += BLOCK_BYTES) dequantizeBlock(src, p, dst, e);
    }

    public static float dotRow(ByteBuffer src, long byteOffset, int elements, float[] x) {
        if (elements % QK != 0 || x.length < elements) throw new IllegalArgumentException("Q4_2 dot shape");
        if (byteOffset > Integer.MAX_VALUE) throw new IllegalArgumentException("offset > 2GiB not supported by ByteBuffer path");
        int p = (int) byteOffset;
        double sum = 0.0;
        for (int e = 0; e < elements; e += QK, p += BLOCK_BYTES) {
            int hb = Short.toUnsignedInt(src.order(ByteOrder.LITTLE_ENDIAN).getShort(p));
            float d = halfToFloat(hb);
            for (int i = 0; i < 8; i++) {
                int q = src.get(p + 2 + i) & 0xff;
                sum += (((q & 0x0f) - 8) * d) * x[e + 2 * i];
                sum += ((((q >>> 4) & 0x0f) - 8) * d) * x[e + 2 * i + 1];
            }
        }
        return (float) sum;
    }

    /** IEEE-754 binary16 -> binary32, dependency free and deterministic. */
    public static float halfToFloat(int h) {
        int s = (h >>> 15) & 1;
        int e = (h >>> 10) & 0x1f;
        int f = h & 0x3ff;
        if (e == 0) {
            if (f == 0) return s == 0 ? 0.0f : -0.0f;
            float v = Math.scalb((float) f, -24);
            return s == 0 ? v : -v;
        }
        if (e == 31) {
            if (f == 0) return s == 0 ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
            return Float.NaN;
        }
        int bits = (s << 31) | ((e - 15 + 127) << 23) | (f << 13);
        return Float.intBitsToFloat(bits);
    }
}
