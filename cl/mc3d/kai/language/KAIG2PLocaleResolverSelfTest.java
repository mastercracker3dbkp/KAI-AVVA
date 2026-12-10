package cl.mc3d.kai.language;

import java.util.List;

public final class KAIG2PLocaleResolverSelfTest {
    private KAIG2PLocaleResolverSelfTest() {}

    public static void main(String[] args) {
        String[] keys = {
            "kai.g2p.locale.alias.gruut.es-cl",
            "kai.g2p.locale.alias.gruut.es-es",
            "kai.g2p.locale.alias.gruut.pt-pt",
            "kai.g2p.locale.alias.gruut.fr-ca",
            "kai.g2p.locale.alias.gruut.it-ch"
        };
        String[] old = new String[keys.length];
        for (int i=0;i<keys.length;i++) old[i]=System.getProperty(keys[i]);
        try {
            System.setProperty(keys[0], "es-es");
            System.setProperty(keys[1], "es-es");
            System.setProperty(keys[2], "pt-br");
            System.setProperty(keys[3], "fr-fr");
            System.setProperty(keys[4], "it-it");

            List<String> supported = List.of(
                    "es-es", "en-us", "en-gb", "pt-br", "fr-fr", "it-it",
                    "de", "zh", "ja", "ko");

            require(KAILanguageResolver.normalize("ES_cl").equals("es-cl"), "normalize es_CL");
            require(KAILanguageResolver.parse("zh-Hant-TW").structuralFallbacks().equals(List.of("zh-hant","zh")), "zh script fallback");

            expect("es-CL", "gruut", supported, "es-es", KAIG2PLocaleResolver.Source.BACKEND_ALIAS);
            expect("es-ES", "gruut", supported, "es-es", KAIG2PLocaleResolver.Source.EXACT);
            expect("en-US", "gruut", supported, "en-us", KAIG2PLocaleResolver.Source.EXACT);
            expect("en-GB", "gruut", supported, "en-gb", KAIG2PLocaleResolver.Source.EXACT);
            expect("pt-PT", "gruut", supported, "pt-br", KAIG2PLocaleResolver.Source.BACKEND_ALIAS);
            expect("fr-CA", "gruut", supported, "fr-fr", KAIG2PLocaleResolver.Source.BACKEND_ALIAS);
            expect("de-DE", "gruut", supported, "de", KAIG2PLocaleResolver.Source.LANGUAGE_BASE);
            expect("it-CH", "gruut", supported, "it-it", KAIG2PLocaleResolver.Source.BACKEND_ALIAS);
            expect("zh-Hant-TW", "gruut", supported, "zh", KAIG2PLocaleResolver.Source.LANGUAGE_BASE);
            expect("ja-JP", "gruut", supported, "ja", KAIG2PLocaleResolver.Source.LANGUAGE_BASE);
            expect("ko-KR", "gruut", supported, "ko", KAIG2PLocaleResolver.Source.LANGUAGE_BASE);

            var chain = KAIG2PLocaleResolver.supportedCandidateChain("es-CL", "gruut", supported);
            require(chain.size()==1 && chain.get(0).locale().equals("es-es"), "runtime supported chain");

            var unsupported = KAIG2PLocaleResolver.resolve("ar-EG", "gruut", supported);
            require(!unsupported.resolved(), "unsupported remains unresolved");
            require(unsupported.source() == KAIG2PLocaleResolver.Source.UNSUPPORTED, "unsupported source");

            System.out.println("[KAI-G2P-LOCALE-RESOLVER-SELFTEST] PASS V6.44.0");
            System.out.println("languages=es,en,pt,fr,de,it,zh,ja,ko");
            System.out.println("order=EXACT->SCRIPT_BASE->LANGUAGE_BASE->BACKEND_ALIAS->GENERIC_ALIAS");
            System.out.println("unsupportedFailsClosed=true");
        } finally {
            for(int i=0;i<keys.length;i++) {
                if(old[i]==null) System.clearProperty(keys[i]); else System.setProperty(keys[i],old[i]);
            }
        }
    }

    private static void expect(String request, String backend, List<String> supported,
                               String selected, KAIG2PLocaleResolver.Source source) {
        var r = KAIG2PLocaleResolver.resolve(request, backend, supported);
        require(r.resolved(), request+" resolved");
        require(r.selectedLocale().equals(selected), request+" selected="+r.selectedLocale());
        require(r.source()==source, request+" source="+r.source());
    }

    private static void require(boolean ok, String what) {
        if(!ok) throw new AssertionError(what);
    }
}
