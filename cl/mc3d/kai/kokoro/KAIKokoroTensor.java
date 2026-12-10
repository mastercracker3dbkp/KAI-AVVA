package cl.mc3d.kai.kokoro;

import java.util.Arrays;

/** Immutable contiguous FP32 tensor used by the Kokoro Java reference path. */
public final class KAIKokoroTensor {
    private final String name;
    private final int[] shape;
    private final float[] data;

    public KAIKokoroTensor(String name, int[] shape, float[] data) {
        this.name = name == null ? "" : name;
        this.shape = shape == null ? new int[0] : shape.clone();
        this.data = data == null ? new float[0] : data;
        long n = 1;
        for (int d : this.shape) {
            if (d < 0) throw new IllegalArgumentException("negative dim");
            n *= d;
        }
        if (n != this.data.length) {
            throw new IllegalArgumentException("tensor " + this.name + " shape="
                    + Arrays.toString(this.shape) + " elements=" + n + " data=" + this.data.length);
        }
    }

    public String name() { return name; }
    public int rank() { return shape.length; }
    public int dim(int i) { return shape[i]; }
    public int[] shape() { return shape.clone(); }
    public int size() { return data.length; }
    public float[] data() { return data; }
    public float get(int i) { return data[i]; }
    public float get2(int i, int j) { return data[i * shape[1] + j]; }
    public float get3(int i, int j, int k) { return data[(i * shape[1] + j) * shape[2] + k]; }

    @Override public String toString() {
        return name + Arrays.toString(shape);
    }
}
