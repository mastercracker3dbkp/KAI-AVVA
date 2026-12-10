package cl.mc3d.kai.kokoro;

/** Regression coverage for Kokoro/Gruut punctuation and markup routing. */
public final class KAIKokoroSymbolRoutingSelfTest {
    public static void main(String[] args) throws Exception {
        var q = KAIKokoroGruutPhonemizer.phonemize("?", "es-es");
        require(q.words()==0, "standalone ? must never be a G2P word");
        require(q.phonemes().contains("?"), "standalone ? remains punctuation inside Gruut output");

        var sentence = KAIKokoroGruutPhonemizer.phonemize("¿Cómo estás?", "es-es");
        require(sentence.words()>=2, "Spanish sentence words required");
        require(sentence.phonemes().endsWith("?"), "sentence-final ? must be preserved");

        var star = KAIKokoroGruutPhonemizer.phonemize("Hola * mundo", "es-es");
        require(star.words()==2, "asterisk must not become a G2P word");
        var hash = KAIKokoroGruutPhonemizer.phonemize("Tema #1", "es-es");
        require(hash.words()==2, "hash must not become a G2P word");

        System.out.println("[KAI-KOKORO-SYMBOL-ROUTING-SELFTEST] PASS V6.45.3 questionWord=false starWord=false hashWord=false");
    }

    private static void require(boolean ok,String msg){if(!ok)throw new AssertionError(msg);}
}
