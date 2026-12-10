package cl.mc3d.kai.kokoro;

import java.util.List;

public final class KAIKokoroChunkPlanningEmptyG2PSelfTest {
    public static void main(String[] args) throws Exception {
        require(KAIKokoroTextChunker.planningFallbackTokenCount("**") == 0, "markdown-only must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("###") == 0, "heading marker must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("?") == 0, "question mark must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("¿") == 0, "opening question mark must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("!") == 0, "exclamation mark must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("#") == 0, "hash must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("*") == 0, "asterisk must be zero");
        require(KAIKokoroTextChunker.planningFallbackTokenCount("gato") > 0, "word must get heuristic tokens");
        String text="**Características generales:** El gato es un mamífero. ### Comportamiento Es ágil y curioso.";
        List<String> chunks=KAIKokoroTextChunker.split(text,24,16, candidate -> {
            if(candidate.equals("**") || candidate.equals("###")) return 0;
            return KAIKokoroTextChunker.planningFallbackTokenCount(candidate);
        });
        require(!chunks.isEmpty(), "chunks required");
        require(chunks.stream().anyMatch(x->x.contains("gato")), "spoken text preserved");
        require(chunks.stream().noneMatch(x->x.equals("**")||x.equals("###")), "markup-only chunks skipped");

        // Regression for V6.45.2: symbol-only candidates must be rejected before
        // the authoritative token counter/G2P is invoked. If this callback runs,
        // the guard failed.
        for (String symbol : List.of("*", "#", "?", "¿", "!", "¡", "...")) {
            final int[] calls = {0};
            List<String> symbolChunks = KAIKokoroTextChunker.split(symbol,24,16,candidate -> {
                calls[0]++;
                throw new AssertionError("G2P/token counter must not receive symbol-only candidate: " + candidate);
            });
            require(calls[0] == 0, "symbol-only candidate must bypass G2P: " + symbol);
            require(symbolChunks.size()==1 && symbolChunks.get(0).isEmpty(), "symbol-only result must be empty chunk: " + symbol);
        }

        final int[] sentenceCalls = {0};
        List<String> sentenceChunks = KAIKokoroTextChunker.split("¿Cómo estás?",24,16,candidate -> {
            sentenceCalls[0]++;
            return 8;
        });
        require(sentenceCalls[0] > 0, "pronounceable sentence must still reach G2P/token counter");
        require(sentenceChunks.size()==1 && sentenceChunks.get(0).equals("¿Cómo estás?"), "sentence punctuation must be preserved");

        System.out.println("[KAI-KOKORO-CHUNK-PLANNING-EMPTY-G2P-SELFTEST] PASS V6.45.3 chunks="+chunks.size()+" symbolGuard=true");
    }
    private static void require(boolean ok,String msg){if(!ok)throw new AssertionError(msg);}
}
