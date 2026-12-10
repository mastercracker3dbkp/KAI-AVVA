# KAI-AVVA V6.45.4 — Kokoro explicit CUDA warmup

`KAISharedKokoroRuntime.warmupCuda(targetTokens, generatorInputTime)` prepares the resident Kokoro CUDA graph before the first real speech chunk.

The warmup does not synthesize or publish audio. It opens the CUDA session, runs representative ALBERT and generator graph passes with synthetic tensors, uploads the exact resident weights reached by those graph paths, primes the pooled activation workspace, synchronizes the lane, and discards the synthetic spectral result before ISTFT.

A successful warmup marks the first real synthesis as `warm=true warmSource=CUDA_EXPLICIT_WARMUP`. Failure resets the speculative CUDA session and leaves normal lazy synthesis/fallback available.

Defaults are selected by Phoenix; AVVA only enforces model/context safety bounds.
