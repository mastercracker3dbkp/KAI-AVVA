package cl.mc3d.kai.kokoro;

import java.util.*;
import java.util.regex.Pattern;

/**
 * Semantic long-text splitter for Kokoro.
 *
 * The supplied counter is authoritative: a chunk is accepted only when its
 * actual Kokoro token count is <= maxTokens.  Boundaries are attempted in the
 * following order: paragraph, sentence, clause, whitespace, Unicode code point.
 */
final class KAIKokoroTextChunker {
    @FunctionalInterface
    interface TokenCounter { int count(String text) throws Exception; }

    private static final Pattern PARAGRAPH = Pattern.compile("(?:\\r?\\n\\s*){2,}");
    private static final Pattern SENTENCE = Pattern.compile("(?<=[.!?¡¿…])\\s+");
    private static final Pattern CLAUSE = Pattern.compile("(?<=[,;:])\\s+");
    private static final Pattern WORD = Pattern.compile("\\s+");
    private static final Pattern[] LEVELS = { PARAGRAPH, SENTENCE, CLAUSE, WORD };

    private KAIKokoroTextChunker() {}

    static List<String> split(String text, int maxTokens, int maxChunks, TokenCounter counter) throws Exception {
        Objects.requireNonNull(counter, "counter");
        if (maxTokens < 4) throw new IllegalArgumentException("Kokoro chunk maxTokens must be >= 4: " + maxTokens);
        if (maxChunks < 1) throw new IllegalArgumentException("Kokoro maxChunks must be >= 1: " + maxChunks);
        String source = text == null ? "" : text.trim();
        if (source.isEmpty()) return List.of("");

        HashMap<String,Integer> cache = new HashMap<>();
        Counter c = s -> cache.computeIfAbsent(s, k -> {
            try { return counter.count(k); }
            catch (RuntimeException e) { throw e; }
            catch (Exception e) { throw new CounterException(e); }
        });

        try {
            // Never send symbol/punctuation-only candidates to G2P during planning.
            // This generalizes the V6.45.1 markdown guard (e.g. ** / ###) to
            // standalone punctuation such as ?, ¿, !, ¡ and other symbols.
            // Punctuation attached to pronounceable text is still counted by the
            // real phonemizer and therefore keeps its prosodic role.
            if (!hasPronounceableContent(source)) return List.of("");
            int sourceTokens = c.count(source);
            if (sourceTokens > 0 && sourceTokens <= maxTokens) return List.of(source);
            ArrayList<String> out = new ArrayList<>();
            splitPiece(source, 0, maxTokens, maxChunks, c, out);
            if (out.isEmpty()) out.add(source);
            if (out.size() > maxChunks) throw new IllegalArgumentException("Kokoro long text requires " + out.size() + " chunks > configured maximum " + maxChunks);
            return List.copyOf(out);
        } catch (CounterException e) {
            Throwable cause = e.getCause();
            if (cause instanceof Exception ex) throw ex;
            throw e;
        }
    }

    private static void splitPiece(String piece, int level, int maxTokens, int maxChunks, Counter counter, List<String> out) {
        String p = piece == null ? "" : piece.trim();
        if (p.isEmpty()) return;
        if (!hasPronounceableContent(p)) return;
        int pieceTokens = counter.count(p);
        if (pieceTokens > 0 && pieceTokens <= maxTokens) {
            out.add(p);
            checkChunkLimit(out, maxChunks);
            return;
        }

        if (level < LEVELS.length) {
            String[] raw = LEVELS[level].split(p);
            ArrayList<String> parts = new ArrayList<>();
            for (String s : raw) if (s != null && !s.isBlank()) parts.add(s.trim());
            if (parts.size() <= 1) {
                splitPiece(p, level + 1, maxTokens, maxChunks, counter, out);
                return;
            }

            StringBuilder current = new StringBuilder();
            for (String part : parts) {
                if (!hasPronounceableContent(part)) continue;
                int partTokens = counter.count(part);
                if (partTokens > maxTokens) {
                    flush(current, out, maxChunks);
                    splitPiece(part, level + 1, maxTokens, maxChunks, counter, out);
                    continue;
                }
                String candidate = current.length() == 0 ? part : current + " " + part;
                int candidateTokens = countPronounceableOnly(counter, candidate);
                if (candidateTokens > 0 && candidateTokens <= maxTokens) {
                    current.setLength(0);
                    current.append(candidate);
                } else {
                    flush(current, out, maxChunks);
                    current.append(part);
                }
            }
            flush(current, out, maxChunks);
            return;
        }

        splitByCodePoint(p, maxTokens, maxChunks, counter, out);
    }

    private static void splitByCodePoint(String text, int maxTokens, int maxChunks, Counter counter, List<String> out) {
        int[] cps = text.codePoints().toArray();
        int start = 0;
        while (start < cps.length) {
            int lo = start + 1, hi = cps.length, best = -1;
            while (lo <= hi) {
                int mid = (lo + hi) >>> 1;
                String candidate = new String(cps, start, mid - start);
                if (countPronounceableOnly(counter, candidate) <= maxTokens) {
                    best = mid;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            if (best <= start) {
                String one = new String(cps, start, 1);
                throw new IllegalArgumentException("Kokoro cannot fit one Unicode code point within " + maxTokens + " tokens: " + one);
            }
            String chunk = new String(cps, start, best - start).trim();
            if (!chunk.isEmpty()) {
                out.add(chunk);
                checkChunkLimit(out, maxChunks);
            }
            start = best;
        }
    }

    private static void flush(StringBuilder current, List<String> out, int maxChunks) {
        if (current.length() == 0) return;
        String s = current.toString().trim();
        current.setLength(0);
        if (!s.isEmpty()) {
            out.add(s);
            checkChunkLimit(out, maxChunks);
        }
    }


    /**
     * Planning guard: pure markup/punctuation/symbol fragments do not require
     * phonemization and must never be offered to the G2P backend.
     */
    private static int countPronounceableOnly(Counter counter, String text) {
        return hasPronounceableContent(text) ? counter.count(text) : 0;
    }

    static int planningFallbackTokenCount(String text) {
        if (text == null || text.isBlank()) return 0;
        int pronounceable=0;
        for(int cp : text.codePoints().toArray()){
            if(Character.isLetterOrDigit(cp)) pronounceable++;
        }
        if(pronounceable==0)return 0;
        // Conservative planning-only approximation: one token per pronounceable
        // code point plus BOS/EOS. Real synthesis still uses actual G2P/tokenization.
        return Math.addExact(2,pronounceable);
    }

    static boolean hasPronounceableContent(String text) {
        return planningFallbackTokenCount(text) > 0;
    }

    private static void checkChunkLimit(List<String> out, int maxChunks) {
        if (out.size() > maxChunks) throw new IllegalArgumentException("Kokoro long text exceeds configured maximum chunks: " + maxChunks);
    }

    @FunctionalInterface
    private interface Counter { int count(String text); }
    private static final class CounterException extends RuntimeException { CounterException(Exception cause) { super(cause); } }
}
