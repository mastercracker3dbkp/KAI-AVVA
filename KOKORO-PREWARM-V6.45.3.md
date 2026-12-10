# KAI-AVVA V6.45.3 — Kokoro CPU/I/O prewarm

`KAISharedKokoroRuntime.prewarm(Path voice, String language)` prepares the node-local Kokoro runtime without synthesizing audio.

It loads/caches the selected voice pack and asks `KAIKokoroGruutPhonemizer.prewarmLanguage(...)` to populate the optional external lexicon cache. The model checkpoint/configuration and WeightNorm cache are already prepared by `KAISharedKokoroRuntime.open(...)` / `KAIKokoroModel.load(...)`.

The CUDA resident graph remains lazy. `KAIKokoroCudaResidentGraph` keeps `session == null` until a real ALBERT/generator call, so prewarm can run during Llama inference without launching Kokoro GPU kernels.

Delegated owners support a new `kokoro.prewarm` local-resource operation with the same behavior.

The V6.45.2 symbol-only planning guard is unchanged.
