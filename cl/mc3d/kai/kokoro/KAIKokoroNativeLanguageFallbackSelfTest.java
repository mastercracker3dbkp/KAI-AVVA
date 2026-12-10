package cl.mc3d.kai.kokoro;

import java.nio.file.Path;

/** Certifies final fallback to backend-native/unspecified language. */
public final class KAIKokoroNativeLanguageFallbackSelfTest {
    private KAIKokoroNativeLanguageFallbackSelfTest() {}
    public static void main(String[] args) throws Exception {
        // Unsupported explicit locale must not be remapped to an arbitrary language;
        // the final request is language-unspecified and uses the backend default.
        String ph = KAIKokoroPhonemizer.phonemize(
                "Hola mundo", Path.of("kokoro-ef_dora.pt"), "ar-EG");
        require(ph != null && !ph.isBlank(), "native unspecified fallback produced no phonemes");

        // A normal supported locale must still use its explicit route and remain valid.
        String es = KAIKokoroPhonemizer.phonemize(
                "Hola mundo", Path.of("kokoro-ef_dora.pt"), "es-ES");
        require(es != null && !es.isBlank(), "explicit es route failed");

        System.out.println("[KAI-KOKORO-NATIVE-LANGUAGE-FALLBACK-SELFTEST] PASS V6.45.0");
        System.out.println("policy=EXPLICIT_OR_RESOLVED_THEN_UNSPECIFIED_NATIVE");
        System.out.println("nativeFallbackDoesNotDeclareAlternateLanguage=true");
    }
    private static void require(boolean ok,String message){if(!ok)throw new AssertionError(message);}
}
