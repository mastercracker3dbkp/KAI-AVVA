# KAI-AVVA V6.45.10 — runtime integration contract

V6.45.10 keeps the V6.45.9 closed-loop scheduling behavior unchanged. It adds a runtime handshake so Phoenix can prove which AVVA arbiter implementation is actually loaded before enabling Llama/Kokoro GPU interleave.

`KAIKokoroGpuArbiter.runtimeContract()` exposes:

- exact AVVA version
- runtime API level
- policy name
- generator-aware / closed-loop capability bits
- balance-metrics-v2 capability
- adaptive snapshot type
- loaded class CodeSource

This prevents a mixed deployment from silently reporting an older policy while newer source files are present on disk.
