# KAI-AVVA V6.45.12 - staged Kokoro synthesis

V6.45.12 adds a two-stage Kokoro API for Phoenix streaming TTS while preserving the final-calibration GPU arbiter from V6.45.11.

`KAIKokoroModel.preparePhonemes(...)` performs the front half of the request: token encoding, resident ALBERT (when enabled), duration/prosody/text processing, CPU decoder mid-pipeline, harmonic source generation and source STFT. It returns an opaque `PreparedSynthesis` carrying the tensors required by the final generator.

`KAIKokoroModel.synthesizePrepared(...)` owns the ordered final generator and ISTFT. A CUDA failure still discards the partial resident-CUDA attempt and restarts the request through the CPU fallback path.

`KAISharedKokoroRuntime.prepareSynthesis(...)` keeps a `KAIModelUse` lease open while a prepared request waits in Phoenix's bounded queue. `PreparedRequest.close()` releases that lease if the request is aborted before rendering. Remote/proxy owners retain the legacy atomic synthesis path because prepared tensors are intentionally not serialized over `KAI_LOCAL_IPC_V2`.

The cross-model arbiter contract is versioned as V6.45.12 / API 64512, with the same `LLAMA_DECODE_PRIORITY_CLOSED_LOOP_FINAL_CALIBRATION` policy as V6.45.11.
