# KAI-AVVA — Local Task Builder (Kokoro v6.45.14, Whisper v6.42.3)

Los wrappers de Kokoro y Whisper omiten sus servidores de loopback si se abren dentro de `KAIStandaloneTestScope` y fallan en lugar de convertirse en proxies. Fuera del ámbito se conserva íntegra la residencia compartida y la delegación anteriores.

---

## V6.45.13 - Bounded multi-inflight Kokoro preparation

V6.45.13 keeps the V6.45.12 staged synthesis API and adds an explicit concurrent-preparation overload used by Phoenix queue iteration 2. Multiple CPU-midpipe preparations may proceed concurrently, while the resident CUDA graph continues to serialize ALBERT/Generator operations internally. The per-request convolution budget is divided by preparation parallelism to avoid multiplying the host worker budget.

See `KOKORO-MULTI-INFLIGHT-V6.45.13.md`.

## V6.45.12 - Staged Kokoro CPU-midpipe / ordered-render pipeline

V6.45.12 retains the V6.45.11 final closed-loop Llama/Kokoro GPU calibration and adds an opaque staged synthesis API. The preparation phase executes G2P, ALBERT and the CPU mid-pipeline through source STFT; the render phase executes the ordered final Generator + ISTFT. Prepared requests hold a model-use lease until rendered or explicitly closed, and proxy owners fall back to the existing atomic synthesis path.

The Generator CUDA lane remains serialized; this release does not enable concurrent Generator requests.

See `KOKORO-PIPELINE-STAGING-V6.45.12.md`.
