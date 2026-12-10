# KAI-AVVA V6.45.13 - bounded multi-inflight preparation

`KAISharedKokoroRuntime.prepareSynthesis(..., int concurrentPreparations)` allows Phoenix to declare the number of concurrent preparation workers. The count does not make the Generator concurrent: `KAIKokoroCudaResidentGraph` still serializes resident CUDA graph operations on its engine lock.

The declared preparation parallelism is used to cap the per-request convolution worker budget. On a 16-CPU host with two preparation workers and a maximum convolution budget of 12, each request is capped at 8 convolution workers. Prepared requests continue to retain their model-use lease until ordered render or explicit close.

The legacy four-argument `prepareSynthesis` entry point remains and delegates with a concurrency value of 1.
