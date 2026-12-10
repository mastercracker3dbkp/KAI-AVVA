package cl.mc3d.kai.whisper;

/**
 * Allocation-free mixed-radix FFT plan used by the Whisper STFT.
 * The 400-point transform factors as 2^4 * 5^2, so this implementation
 * avoids padding to a power of two and preserves Whisper's exact FFT size.
 */
public final class KAIWhisperFft {

    private KAIWhisperFft() {}

    public static final class Plan {
        private final int n;
        private final double[] srcRe;
        private final double[] srcIm;
        private final double[] dstRe;
        private final double[] dstIm;
        private final double[] scratchRe;
        private final double[] scratchIm;

        public Plan(int n) {
            if (n < 1) throw new IllegalArgumentException("n");
            this.n = n;
            this.srcRe = new double[n];
            this.srcIm = new double[n];
            this.dstRe = new double[n];
            this.dstIm = new double[n];
            this.scratchRe = new double[n];
            this.scratchIm = new double[n];
        }

        public int size() { return n; }

        /** Computes |RFFT(x)|^2 for bins [0, n/2]. */
        public void powerSpectrum(float[] realInput, float[] powerOut) {
            if (realInput.length != n) throw new IllegalArgumentException("input length != " + n);
            int bins = n / 2 + 1;
            if (powerOut.length < bins) throw new IllegalArgumentException("powerOut too small");
            for (int i = 0; i < n; i++) {
                srcRe[i] = realInput[i];
                srcIm[i] = 0.0;
            }
            fftRecursive(srcRe, srcIm, 0, 1, n,
                    dstRe, dstIm, 0, scratchRe, scratchIm);
            for (int k = 0; k < bins; k++) {
                double re = dstRe[k];
                double im = dstIm[k];
                powerOut[k] = (float) (re * re + im * im);
            }
        }

        public void transform(float[] realInput, float[] outRe, float[] outIm) {
            if (realInput.length != n || outRe.length < n || outIm.length < n) {
                throw new IllegalArgumentException("FFT buffer size");
            }
            for (int i = 0; i < n; i++) {
                srcRe[i] = realInput[i];
                srcIm[i] = 0.0;
            }
            fftRecursive(srcRe, srcIm, 0, 1, n,
                    dstRe, dstIm, 0, scratchRe, scratchIm);
            for (int i = 0; i < n; i++) {
                outRe[i] = (float) dstRe[i];
                outIm[i] = (float) dstIm[i];
            }
        }
    }

    private static void fftRecursive(double[] srcRe, double[] srcIm,
                                     int srcOffset, int srcStride, int n,
                                     double[] dstRe, double[] dstIm, int dstOffset,
                                     double[] scratchRe, double[] scratchIm) {
        if (n == 1) {
            dstRe[dstOffset] = srcRe[srcOffset];
            dstIm[dstOffset] = srcIm[srcOffset];
            return;
        }

        int radix = smallestFactor(n);
        int m = n / radix;

        // FFT of each decimated subsequence x[j + radix*t].
        for (int j = 0; j < radix; j++) {
            fftRecursive(srcRe, srcIm,
                    srcOffset + j * srcStride,
                    srcStride * radix,
                    m,
                    dstRe, dstIm,
                    dstOffset + j * m,
                    scratchRe, scratchIm);
        }

        // Cooley-Tukey recombination. Output index k = k1 + m*k2.
        final double twoPiOverN = -2.0 * Math.PI / n;
        for (int k1 = 0; k1 < m; k1++) {
            for (int k2 = 0; k2 < radix; k2++) {
                int k = k1 + m * k2;
                double sumRe = 0.0;
                double sumIm = 0.0;
                for (int j = 0; j < radix; j++) {
                    double yr = dstRe[dstOffset + j * m + k1];
                    double yi = dstIm[dstOffset + j * m + k1];
                    double angle = twoPiOverN * j * k;
                    double c = Math.cos(angle);
                    double s = Math.sin(angle);
                    sumRe += yr * c - yi * s;
                    sumIm += yr * s + yi * c;
                }
                scratchRe[k] = sumRe;
                scratchIm[k] = sumIm;
            }
        }
        System.arraycopy(scratchRe, 0, dstRe, dstOffset, n);
        System.arraycopy(scratchIm, 0, dstIm, dstOffset, n);
    }

    private static int smallestFactor(int n) {
        if ((n & 1) == 0) return 2;
        if (n % 3 == 0) return 3;
        if (n % 5 == 0) return 5;
        for (int f = 7; (long) f * f <= n; f += 2) {
            if (n % f == 0) return f;
        }
        return n; // prime: one direct radix-n combine over 1-point children.
    }
}
