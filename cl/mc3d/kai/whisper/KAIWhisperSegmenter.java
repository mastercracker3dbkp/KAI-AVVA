package cl.mc3d.kai.whisper;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** 30-second long-form segmentation and overlap merge helpers for Whisper. */
public final class KAIWhisperSegmenter {
    public static final double DEFAULT_SEGMENT_SECONDS = 30.0;
    public static final double DEFAULT_OVERLAP_SECONDS = 1.0;
    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}]+");

    private KAIWhisperSegmenter() {}

    public static final class Segment {
        public final int index;
        public final double startSeconds;
        public final double endSeconds;
        public final double durationSeconds;

        Segment(int index, double startSeconds, double endSeconds) {
            this.index = index;
            this.startSeconds = startSeconds;
            this.endSeconds = endSeconds;
            this.durationSeconds = Math.max(0.0, endSeconds - startSeconds);
        }

        @Override public String toString() {
            return String.format(Locale.ROOT, "segment=%d start=%.3fs end=%.3fs duration=%.3fs",
                    index, startSeconds, endSeconds, durationSeconds);
        }
    }

    public static final class MergeResult {
        public final String text;
        public final int duplicateWords;

        MergeResult(String text, int duplicateWords) {
            this.text = text;
            this.duplicateWords = duplicateWords;
        }
    }

    public static double configuredSegmentSeconds() {
        return systemDouble("kai.whisper.segmentSeconds", DEFAULT_SEGMENT_SECONDS);
    }

    public static double configuredOverlapSeconds() {
        return systemDouble("kai.whisper.segmentOverlapSeconds", DEFAULT_OVERLAP_SECONDS);
    }

    /**
     * Final-window guard for timestamp-adaptive subtitle mode. Once the physical
     * window already reaches EOF, retrying a residual tail no longer than the
     * configured overlap just reprocesses audio that was already presented to
     * Whisper. On short silence tails this creates progressively smaller windows
     * and can provoke hallucinations such as [BLANK_AUDIO]. Treat that residual
     * as covered and stop. Larger unconsumed tails are still retried.
     */
    public static boolean adaptiveSubtitleTailComplete(double windowEnd,double audioDuration,
                                                       double consumedEnd,double overlapSeconds) {
        if(!Double.isFinite(windowEnd) || !Double.isFinite(audioDuration) || !Double.isFinite(consumedEnd)) return false;
        if(!(audioDuration>0.0)) return true;
        if(windowEnd < audioDuration-0.005) return false;
        double tail=Math.max(0.0,audioDuration-Math.max(0.0,Math.min(audioDuration,consumedEnd)));
        double tolerance=Math.max(0.05,Math.max(0.0,overlapSeconds)+0.005);
        return tail<=tolerance;
    }

    /**
     * Timestamp-adaptive long-form advance used by subtitle mode. Whisper may
     * emit EOT before the theoretical 30 s window end; advancing from the fixed
     * window end would leave an audio gap. The next window therefore begins one
     * overlap interval before the last timestamp that Whisper actually consumed.
     * Silence/no-progress falls back to the ordinary fixed stride.
     */
    public static double nextAdaptiveSubtitleStart(double windowStart,double consumedSeconds,
                                                   double windowDuration,double overlapSeconds) {
        if(!(windowDuration>0.0) || !Double.isFinite(windowDuration)) return windowStart;
        double overlapCap=Math.min(Math.max(0.0,windowDuration*0.5),Math.max(0.0,windowDuration-0.05));
        double overlap=Math.max(0.0,Math.min(overlapSeconds,overlapCap));
        double consumed=Double.isFinite(consumedSeconds)?Math.max(0.0,Math.min(windowDuration,consumedSeconds)):0.0;
        double advance;
        if(consumed>overlap+0.05) {
            advance=consumed-overlap;
        } else {
            advance=Math.max(Math.min(0.25,windowDuration),windowDuration-overlap);
        }
        return windowStart+advance;
    }

    public static List<Segment> plan(double durationSeconds) {
        return plan(durationSeconds, configuredSegmentSeconds(), configuredOverlapSeconds());
    }

    public static List<Segment> plan(double durationSeconds, double segmentSeconds, double overlapSeconds) {
        if (!(durationSeconds > 0.0) || !Double.isFinite(durationSeconds)) return Collections.emptyList();
        if (!(segmentSeconds > 0.0) || segmentSeconds > KAIWhisperConstants.CHUNK_SECONDS + 1e-9) {
            throw new IllegalArgumentException("segmentSeconds must be >0 and <=30: " + segmentSeconds);
        }
        if (!(overlapSeconds >= 0.0) || overlapSeconds >= segmentSeconds) {
            throw new IllegalArgumentException("overlapSeconds must be >=0 and < segmentSeconds: " + overlapSeconds);
        }
        if (durationSeconds <= segmentSeconds + 1e-9) {
            return List.of(new Segment(0, 0.0, durationSeconds));
        }

        List<Segment> out = new ArrayList<>();
        double stride = segmentSeconds - overlapSeconds;
        double start = 0.0;
        double previousEnd = 0.0;
        int index = 0;
        while (start < durationSeconds - 1e-9) {
            double end = Math.min(durationSeconds, start + segmentSeconds);
            double tailAfterFullWindow = durationSeconds - end;
            // Avoid a final almost-empty segment when the current full window can
            // be shifted slightly right without opening a coverage gap.
            if (tailAfterFullWindow > 1e-9 && tailAfterFullWindow <= overlapSeconds + 1e-9) {
                double shifted = Math.max(0.0, durationSeconds - segmentSeconds);
                if (shifted >= start - 1e-9 && shifted <= previousEnd + 1e-9) {
                    start = shifted;
                    end = durationSeconds;
                }
            }
            if (!out.isEmpty() && start > previousEnd + 1e-6) {
                throw new IllegalStateException("Whisper segment plan opened a gap at " + start + " after " + previousEnd);
            }
            Segment s = new Segment(index++, start, end);
            out.add(s);
            previousEnd = end;
            if (end >= durationSeconds - 1e-9) break;
            start += stride;
        }
        return Collections.unmodifiableList(out);
    }

    public static int chunkCount(float[] audio16k) {
        if (audio16k == null || audio16k.length == 0) return 0;
        return (audio16k.length + KAIWhisperConstants.N_SAMPLES - 1) / KAIWhisperConstants.N_SAMPLES;
    }

    public static float[] chunkPadded(float[] audio16k, int chunkIndex) {
        if (audio16k == null) throw new NullPointerException("audio16k");
        if (chunkIndex < 0) throw new IllegalArgumentException("chunkIndex");
        int start = Math.multiplyExact(chunkIndex, KAIWhisperConstants.N_SAMPLES);
        if (start >= audio16k.length && audio16k.length != 0) throw new IllegalArgumentException("chunkIndex out of range");
        float[] out = new float[KAIWhisperConstants.N_SAMPLES];
        int len = Math.max(0, Math.min(out.length, audio16k.length - start));
        if (len > 0) System.arraycopy(audio16k, start, out, 0, len);
        return out;
    }

    public static float[] padOrTrim(float[] audio, int length) {
        if (audio == null) throw new NullPointerException("audio");
        float[] out = new float[length];
        System.arraycopy(audio, 0, out, 0, Math.min(audio.length, length));
        return out;
    }

    /**
     * Text fallback for overlap deduplication when BPE token suffix/prefix does
     * not match exactly. It removes only an adjacent suffix/prefix word match.
     */
    public static MergeResult mergeOverlapText(String previous, String next) {
        String left = previous == null ? "" : previous.trim();
        String right = next == null ? "" : next.trim();
        if (left.isEmpty()) return new MergeResult(right, 0);
        if (right.isEmpty()) return new MergeResult(left, 0);

        List<WordSpan> a = words(left), b = words(right);
        int max = Math.min(24, Math.min(a.size(), b.size()));
        int matched = 0;
        for (int k = max; k >= 1; k--) {
            boolean same = true;
            for (int i = 0; i < k; i++) {
                String aw = a.get(a.size() - k + i).normalized;
                String bw = b.get(i).normalized;
                if (!aw.equals(bw)) { same = false; break; }
            }
            if (same) {
                // One-word dedup is conservative to avoid deleting legitimate
                // repeated short words at a segment boundary.
                if (k >= 2 || b.get(0).normalized.length() >= 6) matched = k;
                break;
            }
        }
        if (matched == 0) return new MergeResult(join(left, right), 0);

        int cut = b.get(matched - 1).end;
        String remainder = right.substring(cut).replaceFirst("^[\\s\\p{P}]+", "").trim();
        return new MergeResult(remainder.isEmpty() ? left : join(left, remainder), matched);
    }

    private static List<WordSpan> words(String s) {
        List<WordSpan> out = new ArrayList<>();
        Matcher m = WORD.matcher(s);
        while (m.find()) out.add(new WordSpan(m.end(), m.group().toLowerCase(Locale.ROOT)));
        return out;
    }

    private static String join(String left, String right) {
        if (left.isEmpty()) return right;
        if (right.isEmpty()) return left;
        char first = right.charAt(0);
        if (",.;:!?)]}".indexOf(first) >= 0) return left + right;
        return left + " " + right;
    }

    private static double systemDouble(String key, double def) {
        String v = System.getProperty(key);
        if (v == null || v.isBlank()) return def;
        try { return Double.parseDouble(v.trim()); }
        catch (NumberFormatException ex) { return def; }
    }

    private static final class WordSpan {
        final int end;
        final String normalized;
        WordSpan(int end, String normalized) { this.end = end; this.normalized = normalized; }
    }
}
