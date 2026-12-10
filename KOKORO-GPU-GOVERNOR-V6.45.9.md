# KAI-AVVA V6.45.9 — closed-loop generator calibration

This release is the final calibration stage of the Llama/Kokoro GPU governor. It preserves explicit Kokoro CUDA warmup/residency and the generator-aware lane introduced in V6.45.8.

The controller starts from the configured generator burst (`32 ms / 4 tokens` by default). Every 24 measured Llama forwards while a generator request is active, it evaluates the Llama EMA/baseline ratio and recent bad-token ratio. Healthy windows expand toward at most `48 ms / 3 tokens`; pressure contracts toward `16 ms / 6 tokens`. Severe pressure contracts immediately to the floor.

New observability includes `generatorKokoroWaitMs`, current calibrated burst/interval, tune state and adjustments, plus a balance certification.
