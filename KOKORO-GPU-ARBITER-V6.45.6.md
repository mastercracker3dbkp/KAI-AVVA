# KAI-AVVA V6.45.6 — adaptive Llama/Kokoro GPU governor

V6.45.6 extends the V6.45.5 cooperative checkpoints with per-generation latency feedback.

Policy:
- Llama token forwards remain the priority lane.
- The first generation tokens calibrate an uncontended decode baseline.
- Kokoro graph checkpoints still drain and wait while a token forward is active.
- If a completed Llama token exceeds the configured latency budget, Kokoro enters a temporary recovery suspension before it may enqueue more GPU work.
- Persistent slowdown switches Kokoro to hard-tail mode for the rest of the generation. The CUDA session, weights and workspace stay resident, so synthesis resumes warm when Llama finishes.
- The policy is non-preemptive; kernels already executing are allowed to finish.

Defaults:
- calibration skip: 4 tokens
- calibration samples: 24 tokens
- latency budget: max(baseline * 1.25, baseline + 20 ms)
- recovery: 250 ms; severe recovery: 500 ms at >= 1.60x baseline
- hard-tail gate: after 64 measured tokens when bad-token ratio >= 0.30 or EMA >= 1.35x baseline

New diagnostics are exposed through `KAIKokoroGpuArbiter.AdaptiveSnapshot`.
