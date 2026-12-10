# KAI-AVVA V6.45.8 — generator-aware GPU interleave

V6.45.8 keeps V6.45.7 budgeted interleave and adds an exact-lifetime generator lane.

Defaults for the heavy Kokoro CUDA generator:
- `kai.kokoro.cuda.arbiter.generator.burst.interval.tokens=4`
- `kai.kokoro.cuda.arbiter.generator.burst.ms=32`
- `kai.kokoro.cuda.arbiter.generator.burst.reduced.ms=16`
- full lane while `badRatio<=0.10` and `ema/baseline<=1.12`
- reduced lane while `badRatio<=0.20` and `ema/baseline<=1.25`

ALBERT keeps the V6.45.7 generic 24/10 ms budget and demand lease. Generator bursts stop early when the generator request ends, so unused budget does not delay Llama.
