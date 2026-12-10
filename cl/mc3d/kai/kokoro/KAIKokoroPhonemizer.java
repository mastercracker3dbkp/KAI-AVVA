package cl.mc3d.kai.kokoro;

import java.io.IOException;
import java.nio.file.Path;
import cl.mc3d.kai.language.KAIG2PLocaleResolver;
import cl.mc3d.kai.language.KAILanguageResolver;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;

/** Kokoro G2P bridge. Native KAI Gruut path first; IPA prefix remains a zero-dependency bypass. */
public final class KAIKokoroPhonemizer {
    private KAIKokoroPhonemizer() {}

    public static String phonemize(String text, Path voicePath) throws IOException, InterruptedException {
        return phonemize(text, voicePath, null, true);
    }

    /** Explicit language authority for semantic response/TTS pipelines. */
    public static String phonemize(String text, Path voicePath, String language) throws IOException, InterruptedException {
        return phonemize(text, voicePath, language, true);
    }

    /** Same G2P path without diagnostic logging; used while planning long-text chunks. */
    static String phonemizeQuiet(String text, Path voicePath) throws IOException, InterruptedException {
        return phonemize(text, voicePath, null, false);
    }

    /** Quiet explicit-language variant used by semantic long-text chunk planning. */
    static String phonemizeQuiet(String text, Path voicePath, String language) throws IOException, InterruptedException {
        return phonemize(text, voicePath, language, false);
    }

    private static String phonemize(String text, Path voicePath, String explicitLanguage, boolean log) throws IOException, InterruptedException {
        if (text == null) return "";
        String trimmed = text.trim();
        if (trimmed.regionMatches(true, 0, "ipa:", 0, 4)) {
            String direct = normalize(trimmed.substring(4));
            if (log) KAIKokoroLog.out("[KAI-KOKORO-G2P]","backend=IPA_DIRECT chars=" + direct.codePointCount(0,direct.length()));
            return direct;
        }
        if (Boolean.getBoolean("kai.kokoro.inputIsIpa")) {
            String direct = normalize(trimmed);
            if (log) KAIKokoroLog.out("[KAI-KOKORO-G2P]","backend=IPA_PROPERTY chars=" + direct.codePointCount(0,direct.length()));
            return direct;
        }

        String requested = languageForRequest(voicePath, explicitLanguage);
        List<String> candidates = runtimeCandidates(requested);
        String source = (explicitLanguage == null || explicitLanguage.isBlank()) ? "VOICE" : "EXPLICIT";
        if (log) KAIKokoroLog.out("[KAI-G2P-ROUTING]",
                "requested=" + requested + " normalized=" + KAILanguageResolver.normalize(requested)
                + " backend=GRUUT candidates=" + String.join(",", candidates));

        List<String> failures = new ArrayList<>();
        KAIKokoroGruutPhonemizer.G2PException lastRetryable = null;
        for (int i=0;i<candidates.size();i++) {
            String candidate = candidates.get(i);
            if (log) KAIKokoroLog.out("[KAI-G2P]",
                    "stage=ATTEMPT backend=GRUUT locale=" + candidate + " index=" + (i+1) + "/" + candidates.size());
            try {
                KAIKokoroGruutPhonemizer.Result result = KAIKokoroGruutPhonemizer.phonemize(trimmed, candidate);
                String ph = normalize(result.phonemes());
                if (ph.isBlank()) {
                    lastRetryable = new KAIKokoroGruutPhonemizer.G2PException(
                            KAIKokoroGruutPhonemizer.FailureReason.EMPTY_PHONEMES, candidate,
                            "KAI Gruut G2P produced no phonemes for language=" + candidate);
                    failures.add(candidate + ":EMPTY_PHONEMES");
                    if (log) KAIKokoroLog.out("[KAI-G2P]",
                            "stage=EMPTY locale=" + candidate + " fallback=" + nextCandidate(candidates, i));
                    continue;
                }
                boolean fallbackUsed = i > 0 || !candidate.equals(KAILanguageResolver.normalize(requested));
                if (log) {
                    KAIKokoroLog.out("[KAI-G2P]",
                            "stage=PASS locale=" + result.language() + " requested=" + requested
                            + " fallbackUsed=" + fallbackUsed + " phonemeChars=" + ph.codePointCount(0, ph.length()));
                    KAIKokoroLog.out("[KAI-KOKORO-G2P]","backend=" + result.backend()
                            + " lang=" + result.language() + " requestedLang=" + requested
                            + " languageSource=" + source
                            + " fallbackUsed=" + fallbackUsed
                            + " words=" + result.words()
                            + " lexiconHits=" + result.lexiconHits()
                            + " oov=" + result.oovWords()
                            + " phonemeChars=" + ph.codePointCount(0, ph.length())
                            + " gruutVersion=" + KAIKokoroGruutPhonemizer.VERSION);
                }
                return ph;
            } catch (KAIKokoroGruutPhonemizer.G2PException ex) {
                if (ex.reason() != KAIKokoroGruutPhonemizer.FailureReason.UNSUPPORTED_LOCALE
                        && ex.reason() != KAIKokoroGruutPhonemizer.FailureReason.EMPTY_PHONEMES) throw ex;
                lastRetryable = ex;
                failures.add(candidate + ":" + ex.reason());
                if (log) KAIKokoroLog.out("[KAI-G2P]",
                        "stage=" + (ex.reason()==KAIKokoroGruutPhonemizer.FailureReason.EMPTY_PHONEMES ? "EMPTY" : "UNSUPPORTED")
                        + " locale=" + candidate + " fallback=" + nextCandidate(candidates, i));
            }
        }
        // Final recovery path: remove the explicit language hint entirely and let
        // the Kokoro/G2P backend use its native/default behavior. This is not a
        // fallback to a different declared language. It is deliberately an
        // UNSPECIFIED request and is allowed only after retryable locale failures.
        if (lastRetryable != null || candidates.isEmpty()) {
            if (log) KAIKokoroLog.out("[KAI-G2P-ROUTING]",
                    "stage=NATIVE_FALLBACK requested=" + requested
                    + " selected=<unspecified> reason="
                    + (lastRetryable == null ? "UNSUPPORTED_LOCALE" : lastRetryable.reason())
                    + " attempts=" + (failures.isEmpty() ? "<none>" : String.join(",", failures)));
            try {
                KAIKokoroGruutPhonemizer.Result nativeResult =
                        KAIKokoroGruutPhonemizer.phonemize(trimmed, null);
                String ph = normalize(nativeResult.phonemes());
                if (!ph.isBlank()) {
                    if (log) {
                        KAIKokoroLog.out("[KAI-G2P]",
                                "stage=NATIVE_PASS requested=" + requested
                                + " selected=<unspecified> backendDefault=" + nativeResult.language()
                                + " fallbackUsed=true phonemeChars=" + ph.codePointCount(0, ph.length()));
                        KAIKokoroLog.out("[KAI-KOKORO-G2P]",
                                "backend=" + nativeResult.backend()
                                + " lang=<unspecified> backendDefault=" + nativeResult.language()
                                + " requestedLang=" + requested
                                + " languageSource=NATIVE_FALLBACK"
                                + " fallbackUsed=true"
                                + " words=" + nativeResult.words()
                                + " lexiconHits=" + nativeResult.lexiconHits()
                                + " oov=" + nativeResult.oovWords()
                                + " phonemeChars=" + ph.codePointCount(0, ph.length())
                                + " gruutVersion=" + KAIKokoroGruutPhonemizer.VERSION);
                    }
                    return ph;
                }
                failures.add("<unspecified>:EMPTY_PHONEMES");
            } catch (KAIKokoroGruutPhonemizer.G2PException ex) {
                if (ex.reason() != KAIKokoroGruutPhonemizer.FailureReason.UNSUPPORTED_LOCALE
                        && ex.reason() != KAIKokoroGruutPhonemizer.FailureReason.EMPTY_PHONEMES) throw ex;
                failures.add("<unspecified>:" + ex.reason());
                if (log) KAIKokoroLog.out("[KAI-G2P]",
                        "stage=NATIVE_FAILED requested=" + requested
                        + " selected=<unspecified> reason=" + ex.reason());
                lastRetryable = ex;
            }
        }
        if (lastRetryable != null) {
            throw new IOException("KAI G2P exhausted locale fallback chain requested=" + requested
                    + " attempts=" + String.join(",", failures), lastRetryable);
        }
        throw new IOException("KAI G2P has no supported locale candidate for requested=" + requested);
    }


    static boolean isEmptyPhonemesFailure(Throwable error) {
        Throwable t=error;
        while(t!=null){
            if(t instanceof KAIKokoroGruutPhonemizer.G2PException g &&
                    g.reason()==KAIKokoroGruutPhonemizer.FailureReason.EMPTY_PHONEMES)return true;
            String m=t.getMessage();
            if(m!=null && m.contains("EMPTY_PHONEMES"))return true;
            t=t.getCause();
        }
        return false;
    }

    static List<String> runtimeCandidates(String requestedLocale) {
        LinkedHashSet<String> out = new LinkedHashSet<>();
        var supported = KAIKokoroGruutPhonemizer.supportedLocales();
        for (var a : KAIG2PLocaleResolver.supportedCandidateChain(requestedLocale, "gruut", supported)) {
            out.add(a.locale());
        }
        // Backend canonicalization is a backend-owned alias vocabulary and is
        // appended after generic BCP-47/property candidates.
        String canonical = KAIKokoroGruutPhonemizer.canonicalLanguage(requestedLocale);
        if (KAIKokoroGruutPhonemizer.isSupportedExact(canonical)) out.add(canonical);
        return List.copyOf(out);
    }

    private static String nextCandidate(List<String> candidates, int index) {
        return index + 1 < candidates.size() ? candidates.get(index + 1) : "<none>";
    }

    private static String normalize(String s) {
        return s.replace('\r',' ').replace('\n',' ').replaceAll("\\s+", " ").trim();
    }

    static String languageForRequest(Path voicePath, String explicitLanguage) {
        if (explicitLanguage != null && !explicitLanguage.isBlank()) {
            return KAILanguageResolver.normalize(explicitLanguage);
        }
        return languageForVoice(voicePath);
    }

    static String languageForVoice(Path p) {
        String n = p == null || p.getFileName() == null ? "a" : p.getFileName().toString().toLowerCase(Locale.ROOT);
        // Allow prefixes such as kokoro-ef_dora.pt by locating the Kokoro language+gender token.
        String stem = n.replaceFirst("\\.(pt|bin|pth)$", "");
        char c = 'a';
        for (int i=0;i<stem.length();i++) {
            char x=stem.charAt(i);
            if ("abefhipjz".indexOf(x) < 0) continue;
            if (i+1<stem.length()) {
                char g=stem.charAt(i+1);
                if ((g=='f'||g=='m') && (i+2==stem.length() || stem.charAt(i+2)=='_' || stem.charAt(i+2)=='-')) { c=x; break; }
            }
        }
        return switch (c) {
            case 'b' -> "en-gb";
            case 'e' -> "es-es";
            case 'f' -> "fr-fr";
            case 'h' -> "hi";
            case 'i' -> "it-it";
            case 'j' -> "ja";
            case 'p' -> "pt-br";
            case 'z' -> "zh";
            default -> "en-us";
        };
    }
}
