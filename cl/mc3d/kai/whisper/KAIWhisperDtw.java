package cl.mc3d.kai.whisper;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Dynamic-time-warping reference used later for Whisper word timestamp alignment. */
public final class KAIWhisperDtw {
    private KAIWhisperDtw() {}

    public static int[][] align(float[][] cost) {
        int rows = cost.length;
        int cols = rows == 0 ? 0 : cost[0].length;
        double[][] dp = new double[rows + 1][cols + 1];
        for (int i = 0; i <= rows; i++) java.util.Arrays.fill(dp[i], Double.POSITIVE_INFINITY);
        dp[0][0] = 0.0;
        byte[][] prev = new byte[rows + 1][cols + 1];
        for (int i = 1; i <= rows; i++) {
            for (int j = 1; j <= cols; j++) {
                double diag = dp[i - 1][j - 1];
                double up = dp[i - 1][j];
                double left = dp[i][j - 1];
                double best = diag; byte p = 0;
                if (up < best) { best = up; p = 1; }
                if (left < best) { best = left; p = 2; }
                dp[i][j] = best + cost[i - 1][j - 1];
                prev[i][j] = p;
            }
        }
        List<int[]> path = new ArrayList<>();
        int i = rows, j = cols;
        while (i > 0 && j > 0) {
            path.add(new int[]{i - 1, j - 1});
            byte p = prev[i][j];
            if (p == 0) { i--; j--; }
            else if (p == 1) i--;
            else j--;
        }
        Collections.reverse(path);
        return path.toArray(new int[path.size()][]);
    }
}
