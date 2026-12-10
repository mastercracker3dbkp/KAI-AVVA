package cl.mc3d.kai.language;

import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

/**
 * Generic locale candidate resolver for any G2P backend.
 *
 * <p>Resolution order is deterministic:</p>
 * <ol>
 *   <li>exact normalized locale,</li>
 *   <li>structural BCP-47 fallbacks (script, then language base),</li>
 *   <li>configured backend/generic aliases.</li>
 * </ol>
 *
 * <p>Alias properties:</p>
 * <pre>
 * kai.g2p.locale.alias.&lt;backend&gt;.&lt;locale&gt;=&lt;target&gt;
 * kai.g2p.locale.alias.&lt;locale&gt;=&lt;target&gt;
 * </pre>
 */
public final class KAIG2PLocaleResolver {
    public static final String VERSION = "V6.44.0";

    private KAIG2PLocaleResolver() {}

    public enum Source {
        EXACT,
        SCRIPT_BASE,
        LANGUAGE_BASE,
        BACKEND_ALIAS,
        GENERIC_ALIAS,
        UNSUPPORTED
    }

    public record Attempt(String locale, Source source, boolean supported) {}

    public record Resolution(
            String backend,
            String requestedLocale,
            String normalizedLocale,
            String selectedLocale,
            Source source,
            boolean fallbackUsed,
            List<Attempt> attempts) {
        public Resolution { attempts = List.copyOf(attempts); }
        public boolean resolved() { return selectedLocale != null && !selectedLocale.isBlank(); }
    }

    public static Resolution resolve(String requestedLocale,
                                     String backend,
                                     Collection<String> supportedLocales) {
        Objects.requireNonNull(supportedLocales, "supportedLocales");
        String backendId = normalizeBackend(backend);
        KAILanguageResolver.LanguageTag tag = KAILanguageResolver.parse(requestedLocale);

        Set<String> supported = new LinkedHashSet<>();
        for (String locale : supportedLocales) {
            String n = KAILanguageResolver.normalize(locale);
            if (!n.isEmpty()) supported.add(n);
        }

        List<Attempt> attempts = new ArrayList<>();
        LinkedHashSet<String> visited = new LinkedHashSet<>();

        Resolution hit = tryCandidate(tag.normalized(), Source.EXACT, backendId, tag, supported, attempts, visited);
        if (hit != null) return hit;

        for (String fallback : tag.structuralFallbacks()) {
            Source source = fallback.equals(tag.language()) ? Source.LANGUAGE_BASE : Source.SCRIPT_BASE;
            hit = tryCandidate(fallback, source, backendId, tag, supported, attempts, visited);
            if (hit != null) return hit;
        }

        // Alias lookup is intentionally after structural fallback. Backend aliases
        // win over global aliases because they know the backend's locale vocabulary.
        for (String keyLocale : aliasLookupKeys(tag)) {
            String backendAlias = property("kai.g2p.locale.alias." + backendId + "." + keyLocale);
            hit = tryCandidate(backendAlias, Source.BACKEND_ALIAS, backendId, tag, supported, attempts, visited);
            if (hit != null) return hit;

            String genericAlias = property("kai.g2p.locale.alias." + keyLocale);
            hit = tryCandidate(genericAlias, Source.GENERIC_ALIAS, backendId, tag, supported, attempts, visited);
            if (hit != null) return hit;
        }

        return new Resolution(backendId, tag.requested(), tag.normalized(), "", Source.UNSUPPORTED,
                false, attempts);
    }


    /**
     * Returns every supported candidate in deterministic resolution order instead
     * of stopping at the first hit. This is used by runtime G2P retry after an
     * otherwise supported locale returns EMPTY_PHONEMES.
     */
    public static List<Attempt> supportedCandidateChain(String requestedLocale,
                                                        String backend,
                                                        Collection<String> supportedLocales) {
        Objects.requireNonNull(supportedLocales, "supportedLocales");
        String backendId = normalizeBackend(backend);
        KAILanguageResolver.LanguageTag tag = KAILanguageResolver.parse(requestedLocale);
        Set<String> supported = new LinkedHashSet<>();
        for (String locale : supportedLocales) {
            String n = KAILanguageResolver.normalize(locale);
            if (!n.isEmpty()) supported.add(n);
        }
        List<Attempt> out = new ArrayList<>();
        LinkedHashSet<String> visited = new LinkedHashSet<>();
        addAttempt(out, visited, tag.normalized(), Source.EXACT, supported);
        for (String fallback : tag.structuralFallbacks()) {
            Source source = fallback.equals(tag.language()) ? Source.LANGUAGE_BASE : Source.SCRIPT_BASE;
            addAttempt(out, visited, fallback, source, supported);
        }
        for (String keyLocale : aliasLookupKeys(tag)) {
            addAttempt(out, visited, property("kai.g2p.locale.alias." + backendId + "." + keyLocale),
                    Source.BACKEND_ALIAS, supported);
            addAttempt(out, visited, property("kai.g2p.locale.alias." + keyLocale),
                    Source.GENERIC_ALIAS, supported);
        }
        return out.stream().filter(Attempt::supported).toList();
    }

    private static void addAttempt(List<Attempt> out, Set<String> visited, String locale,
                                   Source source, Set<String> supported) {
        String candidate = KAILanguageResolver.normalize(locale);
        if (candidate.isEmpty() || !visited.add(candidate)) return;
        out.add(new Attempt(candidate, source, supported.contains(candidate)));
    }

    public static List<String> candidateChain(String requestedLocale, String backend) {
        KAILanguageResolver.LanguageTag tag = KAILanguageResolver.parse(requestedLocale);
        String backendId = normalizeBackend(backend);
        LinkedHashSet<String> result = new LinkedHashSet<>();
        if (!tag.normalized().isEmpty()) result.add(tag.normalized());
        result.addAll(tag.structuralFallbacks());
        for (String keyLocale : aliasLookupKeys(tag)) {
            String a = property("kai.g2p.locale.alias." + backendId + "." + keyLocale);
            if (!a.isEmpty()) result.add(KAILanguageResolver.normalize(a));
            a = property("kai.g2p.locale.alias." + keyLocale);
            if (!a.isEmpty()) result.add(KAILanguageResolver.normalize(a));
        }
        result.remove("");
        return List.copyOf(result);
    }

    private static Resolution tryCandidate(String locale,
                                           Source source,
                                           String backend,
                                           KAILanguageResolver.LanguageTag tag,
                                           Set<String> supported,
                                           List<Attempt> attempts,
                                           Set<String> visited) {
        String candidate = KAILanguageResolver.normalize(locale);
        if (candidate.isEmpty() || !visited.add(candidate)) return null;
        boolean ok = supported.contains(candidate);
        attempts.add(new Attempt(candidate, source, ok));
        if (!ok) return null;
        boolean fallback = source != Source.EXACT;
        return new Resolution(backend, tag.requested(), tag.normalized(), candidate, source, fallback, attempts);
    }

    private static List<String> aliasLookupKeys(KAILanguageResolver.LanguageTag tag) {
        LinkedHashSet<String> keys = new LinkedHashSet<>();
        if (!tag.normalized().isEmpty()) keys.add(tag.normalized());
        keys.addAll(tag.structuralFallbacks());
        return List.copyOf(keys);
    }

    private static String property(String key) {
        String value = System.getProperty(key, "");
        return value == null ? "" : value.trim();
    }

    private static String normalizeBackend(String backend) {
        String b = backend == null ? "generic" : backend.trim().toLowerCase(Locale.ROOT);
        b = b.replaceAll("[^a-z0-9_.-]+", "-");
        return b.isEmpty() ? "generic" : b;
    }
}
