# KAI-AVVA V6.45.5 — cooperative GPU arbitration

Llama decode is treated as the latency-sensitive lane. Phoenix brackets each productive token forward with `KAIKokoroGpuArbiter.llamaDecodeBegin/End`. Kokoro checks the shared arbiter between ALBERT/generator graph operations. When Llama is active, Kokoro synchronizes the CUDA work it already submitted and waits before submitting more kernels.

This is cooperative scheduling, not CUDA kernel preemption. It preserves Kokoro residency/warmup while preventing the generator from queueing a long sequence of kernels ahead of the next Llama token.

Defaults:
- `kai.kokoro.cuda.arbiter.enabled=true`
- `kai.kokoro.cuda.arbiter.park.nanos=50000`

Certification trace should show `pass=1 warm=true`, `arbiterYields>0` while concurrent decode is active, lower Llama token latency than the unarbitrated V6.45.4 run, and successful streaming finalization.
