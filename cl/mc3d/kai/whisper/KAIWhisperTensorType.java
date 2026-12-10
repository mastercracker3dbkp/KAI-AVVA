package cl.mc3d.kai.whisper;

/** Historical ggml tensor type ids needed by legacy whisper.cpp .bin models. */
public enum KAIWhisperTensorType {
    F32(0), F16(1), Q4_0(2), Q4_1(3), Q4_2(4), Q4_3(5), Q5_0(6), Q5_1(7), Q8_0(8), UNKNOWN(-1);

    public final int id;
    KAIWhisperTensorType(int id) { this.id = id; }

    public static KAIWhisperTensorType fromId(int id) {
        for (KAIWhisperTensorType t : values()) if (t.id == id) return t;
        return UNKNOWN;
    }

    public long byteSize(long elements) {
        return switch (this) {
            case F32 -> Math.multiplyExact(elements, 4L);
            case F16 -> Math.multiplyExact(elements, 2L);
            case Q4_0 -> blocks(elements, 32, 18);
            case Q4_1 -> blocks(elements, 32, 20);
            case Q4_2 -> blocks(elements, 16, 10);
            case Q4_3 -> blocks(elements, 16, 12);
            case Q5_0 -> blocks(elements, 32, 22);
            case Q5_1 -> blocks(elements, 32, 24);
            // historical Q8_0 used fp32 scale + 32 signed bytes
            case Q8_0 -> blocks(elements, 32, 36);
            default -> throw new IllegalArgumentException("Unsupported legacy GGML tensor type: " + this);
        };
    }

    private static long blocks(long n, int block, int bytes) {
        if (n % block != 0) throw new IllegalArgumentException("element count " + n + " is not divisible by block " + block);
        return Math.multiplyExact(n / block, (long) bytes);
    }
}
