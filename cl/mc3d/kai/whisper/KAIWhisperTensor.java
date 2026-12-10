package cl.mc3d.kai.whisper;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/** Lazy tensor view over a memory-mapped legacy whisper.cpp ggml model. */
public final class KAIWhisperTensor {
    public final String name;
    /** GGML dimension order: ne[0] is the contiguous dimension. */
    public final int[] ne;
    public final KAIWhisperTensorType type;
    public final long dataOffset;
    public final long byteLength;
    private final ByteBuffer data;

    KAIWhisperTensor(String name, int[] ne, KAIWhisperTensorType type,
                     long dataOffset, long byteLength, ByteBuffer data) {
        this.name = name;
        this.ne = ne.clone();
        this.type = type;
        this.dataOffset = dataOffset;
        this.byteLength = byteLength;
        this.data = data.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
    }

    public long elements() {
        long n = 1;
        for (int v : ne) n = Math.multiplyExact(n, (long) v);
        return n;
    }

    public int contiguousElements() { return ne.length == 0 ? 0 : ne[0]; }
    public long rows() { return ne.length <= 1 ? 1 : elements() / ne[0]; }

    public float[] readAllF32() {
        long n = elements();
        if (n > Integer.MAX_VALUE) throw new IllegalArgumentException("tensor too large to materialize: " + name);
        float[] out = new float[(int) n];
        switch (type) {
            case F32 -> {
                int p = intOffset(dataOffset);
                for (int i = 0; i < out.length; i++) out[i] = data.getFloat(p + i * 4);
            }
            case F16 -> {
                int p = intOffset(dataOffset);
                for (int i = 0; i < out.length; i++) out[i] = KAIWhisperQ4_2.halfToFloat(Short.toUnsignedInt(data.getShort(p + i * 2)));
            }
            case Q4_2 -> KAIWhisperQ4_2.dequantizeRow(data, dataOffset, out.length, out);
            default -> throw new UnsupportedOperationException("materialization not implemented for " + type + " tensor=" + name);
        }
        return out;
    }

    public void readRowF32(int row, float[] dst) {
        int cols = contiguousElements();
        if (row < 0 || row >= rows() || dst.length < cols) throw new IllegalArgumentException("row/dst");
        long offset;
        switch (type) {
            case F32 -> {
                offset = dataOffset + (long) row * cols * 4L;
                int p = intOffset(offset);
                for (int i = 0; i < cols; i++) dst[i] = data.getFloat(p + 4 * i);
            }
            case F16 -> {
                offset = dataOffset + (long) row * cols * 2L;
                int p = intOffset(offset);
                for (int i = 0; i < cols; i++) dst[i] = KAIWhisperQ4_2.halfToFloat(Short.toUnsignedInt(data.getShort(p + 2 * i)));
            }
            case Q4_2 -> {
                if (cols % KAIWhisperQ4_2.QK != 0) throw new IllegalArgumentException("Q4_2 row not block aligned: " + name + " cols=" + cols);
                offset = dataOffset + (long) row * (cols / KAIWhisperQ4_2.QK) * KAIWhisperQ4_2.BLOCK_BYTES;
                KAIWhisperQ4_2.dequantizeRow(data, offset, cols, dst);
            }
            default -> throw new UnsupportedOperationException("row decode not implemented for " + type + " tensor=" + name);
        }
    }

    public float dotRow(int row, float[] x) {
        int cols = contiguousElements();
        if (row < 0 || row >= rows() || x.length < cols) throw new IllegalArgumentException("row/x");
        if (type == KAIWhisperTensorType.Q4_2) {
            long offset = dataOffset + (long) row * (cols / KAIWhisperQ4_2.QK) * KAIWhisperQ4_2.BLOCK_BYTES;
            return KAIWhisperQ4_2.dotRow(data, offset, cols, x);
        }
        float[] tmp = new float[cols];
        readRowF32(row, tmp);
        double sum = 0;
        for (int i = 0; i < cols; i++) sum += tmp[i] * x[i];
        return (float) sum;
    }

    private static int intOffset(long value) {
        if (value < 0 || value > Integer.MAX_VALUE) throw new IllegalArgumentException("mapped offset exceeds ByteBuffer range: " + value);
        return (int) value;
    }

    @Override public String toString() {
        return name + " " + type + " ne=" + Arrays.toString(ne) + " offset=" + dataOffset + " bytes=" + byteLength;
    }
}
