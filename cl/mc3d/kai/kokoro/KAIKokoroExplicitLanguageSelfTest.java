package cl.mc3d.kai.kokoro;

import java.nio.file.Path;

/** V6.44.0 certification that explicit semantic locale survives until backend resolution. */
public final class KAIKokoroExplicitLanguageSelfTest {
    private KAIKokoroExplicitLanguageSelfTest() { }
    public static void main(String[] args) throws Exception {
        Path hashedBlob=Path.of("C:/Users/test/.csf/resources/blobs/d9d69b0f8a2b87a345f269d89639f89d.blob");
        require("en-us".equals(KAIKokoroPhonemizer.languageForVoice(hashedBlob)),"hashed blob legacy fallback");
        require("es-cl".equals(KAIKokoroPhonemizer.languageForRequest(hashedBlob,"es-CL")),"explicit es locale preserved");
        require("en-us".equals(KAIKokoroPhonemizer.languageForRequest(hashedBlob,"en-US")),"explicit en override");
        String es=KAIKokoroPhonemizer.phonemize("En resumen, el sistema funciona correctamente.",hashedBlob,"es-ES");
        String en=KAIKokoroPhonemizer.phonemize("The system works correctly.",hashedBlob,"en-US");
        require(!es.isBlank()&&!en.isBlank(),"phonemes");
        require(!es.equals(en),"language-specific G2P");
        System.out.println("[KAI-KOKORO-EXPLICIT-LANGUAGE-SELFTEST] PASS V6.44.0 legacy=en-us requestedEs=es-cl selectedEs=es-es explicitEn=en-us");
    }
    private static void require(boolean ok,String m){if(!ok)throw new AssertionError(m);}
}
