# KAI-AVVA V6.45.7 — budgeted Llama/Kokoro GPU interleave

V6.45.7 keeps Llama decode latency-sensitive, but prevents Kokoro starvation by granting short GPU opportunity windows between productive Llama token forwards when recent Kokoro demand exists and the Llama latency model is healthy.

Defaults:
- `kai.kokoro.cuda.arbiter.burst.enabled=true`
- `kai.kokoro.cuda.arbiter.burst.interval.tokens=8`
- `kai.kokoro.cuda.arbiter.burst.ms=24`
- `kai.kokoro.cuda.arbiter.burst.reduced.ms=10`
- `kai.kokoro.cuda.arbiter.burst.demand.lease.ms=350`
- full burst only while bad-ratio <= 3% and EMA <= 1.10x baseline
- reduced burst while bad-ratio <= 8% and EMA <= 1.20x baseline
- no bursts during recovery or hard-tail state
- hard-tail now requires BOTH sustained bad-token ratio and elevated EMA latency.

The Llama wait is deliberately outside per-token forward timing, so the adaptive latency model measures GPU contention rather than the governor's intentional sharing budget.
