package cl.mc3d.kai.whisper;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Dependency-free Java port of the byte-level BPE algorithm used by Whisper's
 * tiktoken assets (gpt2.tiktoken / multilingual.tiktoken).
 *
 * The vocabulary file is intentionally external: it is model data, not code.
 */
public final class KAIWhisperTokenizer {
    private static final Pattern PRETOKEN = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");

    // Official Whisper language token ordering. Models may expose only the
    // first numLanguages entries.
    public static final String[] LANGUAGE_CODES = {
            "en","zh","de","es","ru","ko","fr","ja","pt","tr","pl","ca","nl","ar","sv","it",
            "id","hi","fi","vi","he","uk","el","ms","cs","ro","da","hu","ta","no","th","ur",
            "hr","bg","lt","la","mi","ml","cy","sk","te","fa","lv","bn","sr","az","sl","kn","et",
            "mk","br","eu","is","hy","ne","mn","bs","kk","sq","sw","gl","mr","pa","si","km","sn",
            "yo","so","af","oc","ka","be","tg","sd","gu","am","yi","lo","uz","fo","ht","ps","tk","nn",
            "mt","sa","lb","my","bo","tl","mg","as","tt","haw","ln","ha","ba","jw","su","yue"
    };

    private final Map<ByteKey, Integer> ranks;
    private final Map<Integer, byte[]> tokenBytes;
    private final Map<String, Integer> specialTokens;
    private final Map<Integer, String> reverseSpecials;
    private final int numLanguages;

    private KAIWhisperTokenizer(Map<ByteKey, Integer> ranks,
                                Map<Integer, byte[]> tokenBytes,
                                Map<String, Integer> specialTokens,
                                int numLanguages) {
        this.ranks = ranks;
        this.tokenBytes = tokenBytes;
        this.specialTokens = specialTokens;
        this.numLanguages = numLanguages;
        Map<Integer, String> reverse = new HashMap<>();
        for (Map.Entry<String, Integer> e : specialTokens.entrySet()) reverse.put(e.getValue(), e.getKey());
        this.reverseSpecials = Collections.unmodifiableMap(reverse);
    }

    /** Builds the Whisper tokenizer directly from the vocabulary embedded in a legacy ggml model. */
    public static KAIWhisperTokenizer fromEmbeddedVocabulary(List<byte[]> vocabulary, int modelNVocab) {
        if (vocabulary == null || vocabulary.isEmpty()) throw new IllegalArgumentException("empty embedded vocabulary");
        Map<ByteKey, Integer> ranks = new HashMap<>();
        Map<Integer, byte[]> reverse = new HashMap<>();
        for (int i = 0; i < vocabulary.size(); i++) {
            byte[] token = vocabulary.get(i).clone();
            ranks.put(new ByteKey(token), i);
            reverse.put(i, token);
        }
        boolean multilingual = modelNVocab >= 51865;
        int numLanguages = multilingual ? Math.max(0, Math.min(LANGUAGE_CODES.length, modelNVocab - 51766)) : 0;

        // Legacy ggml Whisper files can expose one or more placeholder entries in the
        // serialized vocabulary beyond the mergeable-rank range.  The special-token
        // ids are defined by the model vocabulary size, not by vocabulary.size().
        // multilingual medium: 51865 - (2 + 99 + 6 + 1501) = 50257.
        int specialCount = 2 + numLanguages + 6 + 1501;
        int computedSpecialStart = modelNVocab - specialCount;
        final int specialStart = computedSpecialStart > 0 ? computedSpecialStart : vocabulary.size();

        // Never let a serialized placeholder shadow a Whisper special token.
        if (vocabulary.size() > specialStart) {
            ranks.entrySet().removeIf(e -> e.getValue() >= specialStart);
            reverse.keySet().removeIf(id -> id >= specialStart);
        }

        int next = specialStart;
        LinkedHashMap<String, Integer> specials = new LinkedHashMap<>();
        List<String> ordered = new ArrayList<>();
        ordered.add("<|endoftext|>");
        ordered.add("<|startoftranscript|>");
        for (int i = 0; i < numLanguages; i++) ordered.add("<|" + LANGUAGE_CODES[i] + "|>");
        ordered.add("<|translate|>");
        ordered.add("<|transcribe|>");
        ordered.add("<|startoflm|>");
        ordered.add("<|startofprev|>");
        ordered.add("<|nospeech|>");
        ordered.add("<|notimestamps|>");
        for (int i = 0; i <= 1500; i++) ordered.add(String.format(Locale.ROOT, "<|%.2f|>", i * 0.02));
        for (String token : ordered) specials.put(token, next++);
        return new KAIWhisperTokenizer(Collections.unmodifiableMap(ranks), Collections.unmodifiableMap(reverse),
                Collections.unmodifiableMap(specials), numLanguages);
    }

    public static KAIWhisperTokenizer load(File tiktokenFile, int numLanguages) throws IOException {
        if (tiktokenFile == null || !tiktokenFile.isFile()) throw new FileNotFoundException(String.valueOf(tiktokenFile));
        if (numLanguages < 0 || numLanguages > LANGUAGE_CODES.length) throw new IllegalArgumentException("numLanguages");
        Map<ByteKey, Integer> ranks = new HashMap<>();
        Map<Integer, byte[]> reverse = new HashMap<>();
        Base64.Decoder decoder = Base64.getDecoder();
        try (BufferedReader br = Files.newBufferedReader(tiktokenFile.toPath(), StandardCharsets.US_ASCII)) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                int sp = line.lastIndexOf(' ');
                if (sp <= 0) throw new IOException("Invalid tiktoken line: " + line);
                byte[] bytes = decoder.decode(line.substring(0, sp));
                int rank = Integer.parseInt(line.substring(sp + 1).trim());
                ByteKey key = new ByteKey(bytes);
                ranks.put(key, rank);
                reverse.put(rank, bytes);
            }
        }
        int nVocab = ranks.size();
        LinkedHashMap<String, Integer> specials = new LinkedHashMap<>();
        List<String> ordered = new ArrayList<>();
        ordered.add("<|endoftext|>");
        ordered.add("<|startoftranscript|>");
        for (int i = 0; i < numLanguages; i++) ordered.add("<|" + LANGUAGE_CODES[i] + "|>");
        ordered.add("<|translate|>");
        ordered.add("<|transcribe|>");
        ordered.add("<|startoflm|>");
        ordered.add("<|startofprev|>");
        ordered.add("<|nospeech|>");
        ordered.add("<|notimestamps|>");
        for (int i = 0; i <= 1500; i++) ordered.add(String.format(Locale.ROOT, "<|%.2f|>", i * 0.02));
        for (String token : ordered) specials.put(token, nVocab++);
        return new KAIWhisperTokenizer(Collections.unmodifiableMap(ranks), Collections.unmodifiableMap(reverse),
                Collections.unmodifiableMap(specials), numLanguages);
    }

    public int numLanguages() { return numLanguages; }
    public int specialToken(String token) {
        Integer id = specialTokens.get(token);
        if (id == null) throw new IllegalArgumentException("Unknown special token: " + token);
        return id;
    }
    public int eot() { return specialToken("<|endoftext|>"); }
    public int sot() { return specialToken("<|startoftranscript|>"); }
    public int noSpeech() { return specialToken("<|nospeech|>"); }
    public int noTimestamps() { return specialToken("<|notimestamps|>"); }
    public int timestampBegin() { return specialToken("<|0.00|>"); }
    public int transcribe() { return specialToken("<|transcribe|>"); }
    public int translate() { return specialToken("<|translate|>"); }
    public int languageToken(String code) { return specialToken("<|" + code.toLowerCase(Locale.ROOT) + "|>"); }
    public int languageTokenByIndex(int index) {
        if(index<0 || index>=numLanguages) throw new IllegalArgumentException("language index");
        return languageToken(LANGUAGE_CODES[index]);
    }
    public String languageCodeByIndex(int index) {
        if(index<0 || index>=numLanguages) throw new IllegalArgumentException("language index");
        return LANGUAGE_CODES[index];
    }
    public boolean isSpecial(int id) { return reverseSpecials.containsKey(id); }
    public boolean isTimestamp(int id) { return id>=timestampBegin(); }

    public int[] initialSequence(String languageCode, String task, boolean withoutTimestamps) {
        ArrayList<Integer> ids = new ArrayList<>();
        ids.add(sot());
        if (languageCode != null) ids.add(languageToken(languageCode));
        if (task != null) ids.add(specialToken("<|" + task.toLowerCase(Locale.ROOT) + "|>"));
        if (withoutTimestamps) ids.add(noTimestamps());
        int[] out = new int[ids.size()];
        for (int i = 0; i < out.length; i++) out[i] = ids.get(i);
        return out;
    }

    /** Encodes ordinary text; special-token parsing is intentionally explicit via specialToken(). */
    public int[] encode(String text) {
        ArrayList<Integer> out = new ArrayList<>();
        Matcher matcher = PRETOKEN.matcher(text);
        while (matcher.find()) {
            byte[] piece = matcher.group().getBytes(StandardCharsets.UTF_8);
            encodePiece(piece, out);
        }
        int[] ids = new int[out.size()];
        for (int i = 0; i < ids.length; i++) ids[i] = out.get(i);
        return ids;
    }

    public String decode(int[] ids) {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        StringBuilder text = new StringBuilder();
        for (int id : ids) {
            String special = reverseSpecials.get(id);
            if (special != null) {
                flushUtf8(bytes, text);
                text.append(special);
                continue;
            }
            byte[] token = tokenBytes.get(id);
            if (token == null) throw new IllegalArgumentException("Unknown token id: " + id);
            bytes.write(token, 0, token.length);
        }
        flushUtf8(bytes, text);
        return text.toString();
    }

    public String decodeTextOnly(int[] ids) {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int id : ids) {
            if (reverseSpecials.containsKey(id)) continue;
            byte[] token = tokenBytes.get(id);
            if (token != null) bytes.write(token, 0, token.length);
        }
        return new String(bytes.toByteArray(), StandardCharsets.UTF_8);
    }

    private static void flushUtf8(ByteArrayOutputStream bytes, StringBuilder text) {
        if (bytes.size() == 0) return;
        text.append(new String(bytes.toByteArray(), StandardCharsets.UTF_8));
        bytes.reset();
    }

    private void encodePiece(byte[] piece, List<Integer> output) {
        ByteKey whole = new ByteKey(piece);
        Integer direct = ranks.get(whole);
        if (direct != null) { output.add(direct); return; }

        ArrayList<byte[]> parts = new ArrayList<>(piece.length);
        for (byte b : piece) parts.add(new byte[]{b});
        while (parts.size() > 1) {
            int bestIndex = -1;
            int bestRank = Integer.MAX_VALUE;
            byte[] bestMerged = null;
            for (int i = 0; i + 1 < parts.size(); i++) {
                byte[] merged = concat(parts.get(i), parts.get(i + 1));
                Integer rank = ranks.get(new ByteKey(merged));
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIndex = i;
                    bestMerged = merged;
                }
            }
            if (bestIndex < 0) break;
            parts.set(bestIndex, bestMerged);
            parts.remove(bestIndex + 1);
        }
        for (byte[] part : parts) {
            Integer rank = ranks.get(new ByteKey(part));
            if (rank == null) throw new IllegalStateException("No BPE rank for byte sequence " + Arrays.toString(part));
            output.add(rank);
        }
    }

    private static byte[] concat(byte[] a, byte[] b) {
        byte[] out = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }

    private static final class ByteKey {
        final byte[] bytes;
        final int hash;
        ByteKey(byte[] bytes) { this.bytes = bytes.clone(); this.hash = Arrays.hashCode(this.bytes); }
        @Override public int hashCode() { return hash; }
        @Override public boolean equals(Object o) { return o instanceof ByteKey k && Arrays.equals(bytes, k.bytes); }
    }
}
