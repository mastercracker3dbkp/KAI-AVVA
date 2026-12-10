# KAI-AVVA V6.45.2 — Kokoro symbol-only planning guard

## Root cause verified in V6.45.1

`*` and `#` are not replaced before Gruut. They are not part of `KAIKokoroGruutPhonemizer.TOKEN`, so they do not become G2P words. V6.45.1 handled their markup-only planning case by treating candidates with no letters/digits as zero-token candidates after an EMPTY_PHONEMES result.

`?` is different: it is explicitly recognized as punctuation and can produce a valid punctuation phoneme/token. Therefore a standalone `?` candidate could reach the planning token counter/G2P before the chunker decided whether the candidate had pronounceable content.

## Fix

The chunk planner now checks `hasPronounceableContent(...)` before invoking the authoritative token counter at every planning level. Pure punctuation/markup/symbol candidates such as `*`, `#`, `?`, `¿`, `!`, `¡`, and `...` are skipped without calling G2P.

Punctuation attached to spoken text is preserved. `¿Cómo estás?` still reaches Gruut and the final `?` remains punctuation/prosody.

A defense-in-depth guard in `phonemizeWord(...)` also refuses to treat a token with no letter/digit as a word, preventing word-level failures such as `word='?'`, `word='*'`, or `word='#'` even if a future/alternate tokenization path reaches that method.

## Runtime fingerprint

`KAIKokoroGruutPhonemizer.VERSION = V6.45.2` and successful G2P logs now include `gruutVersion=V6.45.2`, allowing the deployed class to be verified and making stale/duplicate classpath copies visible.

## Validation

PASS:
- `KAIKokoroChunkPlanningEmptyG2PSelfTest` — symbol-only candidates do not call the token counter/G2P.
- `KAIKokoroSymbolRoutingSelfTest` — `?` is punctuation with zero G2P words; `*` and `#` do not become G2P words in normal text.
- `KAIKokoroLongTextSelfTest` — existing long-text chunking unchanged.
- `KAIKokoroExplicitLanguageSelfTest` — explicit Spanish and English language behavior unchanged.
- `KAIKokoroG2PLocaleIntegrationSelfTest` — locale routing unchanged.
- `KAIKokoroG2PRetryPolicySelfTest` — retry semantics unchanged.
- `KAIKokoroNativeLanguageFallbackSelfTest` — native fallback semantics unchanged.

This release deliberately does not remove or null `es-es`; the locale policy is unchanged.
