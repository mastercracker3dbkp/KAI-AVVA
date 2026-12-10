package cl.mc3d.kai.language;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

/**
 * Backend-neutral language/locale normalization for KAI.
 *
 * <p>This class deliberately does not know Kokoro, Gruut, Whisper or any
 * concrete model. It turns a requested locale into normalized BCP-47-like
 * tokens that backend-specific resolvers can consume.</p>
 */
public final class KAILanguageResolver {
    public static final String VERSION = "V6.43.0";

    private KAILanguageResolver() {}

    public record LanguageTag(
            String requested,
            String normalized,
            String language,
            String script,
            String region,
            List<String> structuralFallbacks) {
        public LanguageTag {
            structuralFallbacks = List.copyOf(structuralFallbacks);
        }
    }

    public static LanguageTag parse(String requestedLocale) {
        String requested = requestedLocale == null ? "" : requestedLocale.trim();
        String normalized = normalize(requested);
        if (normalized.isEmpty()) {
            return new LanguageTag(requested, "", "", "", "", List.of());
        }

        String[] parts = normalized.split("-");
        String language = parts.length == 0 ? "" : parts[0];
        String script = "";
        String region = "";
        for (int i = 1; i < parts.length; i++) {
            String p = parts[i];
            if (script.isEmpty() && p.length() == 4 && letters(p)) {
                script = p;
            } else if (region.isEmpty() && ((p.length() == 2 && letters(p)) || (p.length() == 3 && digits(p)))) {
                region = p;
            }
        }

        LinkedHashSet<String> fallbacks = new LinkedHashSet<>();
        // Keep script before dropping to the base language. This matters for
        // families such as zh-Hant/zh-Hans while remaining generic.
        if (!language.isEmpty() && !script.isEmpty()) fallbacks.add(language + "-" + script);
        if (!language.isEmpty()) fallbacks.add(language);
        fallbacks.remove(normalized);
        return new LanguageTag(requested, normalized, language, script, region, new ArrayList<>(fallbacks));
    }

    /** Lower-case, separator-stable form used for matching and property keys. */
    public static String normalize(String locale) {
        if (locale == null) return "";
        String raw = locale.trim().replace('_', '-').replaceAll("-+", "-");
        raw = raw.replaceAll("^-|-$", "");
        if (raw.isEmpty()) return "";
        String[] pieces = raw.split("-");
        List<String> kept = new ArrayList<>(pieces.length);
        for (String p : pieces) {
            String q = p.trim().toLowerCase(Locale.ROOT);
            if (!q.isEmpty()) kept.add(q);
        }
        return String.join("-", kept);
    }

    public static List<String> uniqueNormalized(List<String> values) {
        Objects.requireNonNull(values, "values");
        Set<String> out = new LinkedHashSet<>();
        for (String value : values) {
            String n = normalize(value);
            if (!n.isEmpty()) out.add(n);
        }
        return List.copyOf(out);
    }

    private static boolean letters(String s) {
        for (int i = 0; i < s.length(); i++) if (!Character.isLetter(s.charAt(i))) return false;
        return true;
    }

    private static boolean digits(String s) {
        for (int i = 0; i < s.length(); i++) if (!Character.isDigit(s.charAt(i))) return false;
        return true;
    }
}
