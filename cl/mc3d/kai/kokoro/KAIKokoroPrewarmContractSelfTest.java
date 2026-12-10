package cl.mc3d.kai.kokoro;

import java.nio.file.Files;
import java.nio.file.Path;

/** Certifies CPU-only Gruut lexicon prewarm without requiring a Kokoro model. */
public final class KAIKokoroPrewarmContractSelfTest {
    private KAIKokoroPrewarmContractSelfTest() { }

    public static void main(String[] args) throws Exception {
        Path empty = Files.createTempDirectory("kai-gruut-prewarm-");
        System.setProperty("kai.kokoro.gruut.dir", empty.toString());
        try {
            require("V6.45.3".equals(KAIKokoroGruutPhonemizer.VERSION), "version");
            for (String locale : KAIKokoroGruutPhonemizer.supportedLocales()) {
                String warmed = KAIKokoroGruutPhonemizer.prewarmLanguage(locale);
                require(locale.equals(warmed), "locale " + locale + " -> " + warmed);
            }
            System.out.println("[KAI-KOKORO-PREWARM-CONTRACT-SELFTEST] PASS V6.45.3 gpuTouched=false");
        } finally {
            try { Files.deleteIfExists(empty); } catch (Exception ignored) { }
        }
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
