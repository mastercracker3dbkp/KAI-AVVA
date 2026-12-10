# KAI-AVVA V6.45.11 — final closed-loop GPU calibration

The Generator starts at 32 ms every 4 Llama tokens. The controller observes 32-token windows while Generator CUDA work is active. It expands only after healthy windows and measured Generator starvation, changing one dimension at a time. Defaults: healthy gate EMA <= 1.08x and bad-token ratio <= 0.08; guard zone EMA <= 1.14x and bad ratio <= 0.12; max burst 44 ms; minimum interval 3 tokens. Pressure rolls back to the most aggressive previously proven-safe budget before contracting further.

Generator active wall time and arbitration wait are measured explicitly. `generatorWaitRatio` is used in final certification. Token recovery is scaled from the calibrated Llama baseline (0.85 token normal, 1.75 tokens severe) and capped at 120/240 ms.

Final observability includes `generatorActiveMs`, `generatorWaitRatio`, tune-window health/pressure/stability counters, rollback count, best proven burst/interval, current calibration phase, and `balanceCertification`.
