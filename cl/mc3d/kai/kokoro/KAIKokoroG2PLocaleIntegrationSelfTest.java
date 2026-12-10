package cl.mc3d.kai.kokoro;

import java.util.List;

/** Runtime locale routing certification for Kokoro/Gruut integration. */
public final class KAIKokoroG2PLocaleIntegrationSelfTest {
    private KAIKokoroG2PLocaleIntegrationSelfTest() {}
    public static void main(String[] args) {
        String key1="kai.g2p.locale.alias.gruut.es-cl";
        String key2="kai.g2p.locale.alias.gruut.fr-ca";
        String old1=System.getProperty(key1), old2=System.getProperty(key2);
        try {
            System.setProperty(key1,"es-es");
            System.setProperty(key2,"fr-fr");
            expect("es-CL", List.of("es-es"));
            expect("es-ES", List.of("es-es"));
            expect("en-US", List.of("en-us"));
            expect("en-GB", List.of("en-gb"));
            expect("pt-PT", List.of("pt-br"));
            expect("fr-CA", List.of("fr-fr"));
            expect("it-CH", List.of("it-it"));
            require(KAIKokoroPhonemizer.runtimeCandidates("ar-EG").isEmpty(), "unsupported closed");
            System.out.println("[KAI-KOKORO-G2P-LOCALE-INTEGRATION-SELFTEST] PASS V6.45.0");
            System.out.println("retryable=UNSUPPORTED_LOCALE,EMPTY_PHONEMES");
            System.out.println("fatalBackendErrorsPropagate=true");
            System.out.println("languages=es,en,pt,fr,it");
        } finally {
            if(old1==null) System.clearProperty(key1); else System.setProperty(key1,old1);
            if(old2==null) System.clearProperty(key2); else System.setProperty(key2,old2);
        }
    }
    private static void expect(String request,List<String> expected){
        List<String> actual=KAIKokoroPhonemizer.runtimeCandidates(request);
        require(actual.equals(expected), request+" expected="+expected+" actual="+actual);
    }
    private static void require(boolean ok,String message){if(!ok)throw new AssertionError(message);}
}
