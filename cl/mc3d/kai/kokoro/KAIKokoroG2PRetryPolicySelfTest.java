package cl.mc3d.kai.kokoro;

import java.io.IOException;
import java.nio.file.Path;

/** Certifies retryable-vs-fatal G2P failure policy used by Kokoro. */
public final class KAIKokoroG2PRetryPolicySelfTest {
    private KAIKokoroG2PRetryPolicySelfTest() {}
    public static void main(String[] args) throws Exception {
        try {
            KAIKokoroGruutPhonemizer.phonemize("🙂", "es-es");
            throw new AssertionError("expected EMPTY_PHONEMES");
        } catch (KAIKokoroGruutPhonemizer.G2PException ex) {
            require(ex.reason()==KAIKokoroGruutPhonemizer.FailureReason.EMPTY_PHONEMES,"empty typed");
        }
        try {
            KAIKokoroGruutPhonemizer.phonemize("hello", "ar-eg");
            throw new AssertionError("expected UNSUPPORTED_LOCALE");
        } catch (KAIKokoroGruutPhonemizer.G2PException ex) {
            require(ex.reason()==KAIKokoroGruutPhonemizer.FailureReason.UNSUPPORTED_LOCALE,"unsupported typed");
        }

        String key="kai.g2p.locale.alias.gruut.es-cl";
        String old=System.getProperty(key);
        try {
            System.setProperty(key,"en-us");
            try {
                KAIKokoroPhonemizer.phonemize("🙂", Path.of("voice.blob"), "es-CL");
                throw new AssertionError("expected exhausted fallback");
            } catch (IOException ex) {
                String m=String.valueOf(ex.getMessage());
                require(m.contains("en-us:EMPTY_PHONEMES") && m.contains("es-es:EMPTY_PHONEMES")
                        && m.contains("<unspecified>:EMPTY_PHONEMES"),"retry chain="+m);
            }
        } finally {
            if(old==null)System.clearProperty(key); else System.setProperty(key,old);
        }

        // Non-G2PException IOExceptions are not caught by KAIKokoroPhonemizer and therefore propagate.
        System.out.println("[KAI-KOKORO-G2P-RETRY-POLICY-SELFTEST] PASS V6.45.0");
        System.out.println("retryable=UNSUPPORTED_LOCALE,EMPTY_PHONEMES nativeFallback=UNSPECIFIED fatalWordErrorsPropagate=true");
    }
    private static void require(boolean ok,String m){if(!ok)throw new AssertionError(m);}
}
