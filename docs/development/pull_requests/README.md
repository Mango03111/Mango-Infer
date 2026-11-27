# Pull request records

| PR | Change | Status | Record |
|---|---|---|---|
| [#2](https://github.com/Mango03111/Mango-Infer/pull/2) | Single GPU runtime execution | Validated; merge state in PR | [Features and validation](0002-runtime-execution.md) |
| [#3](https://github.com/Mango03111/Mango-Infer/pull/3) | Engine control and worker execution | Merged; implementation and validation complete | [Control plane and validation](0003-engine-control-plane.md) |
| [#5](https://github.com/Mango03111/Mango-Infer/pull/5) | Runtime and control-plane integration | Merged; implementation and validation complete | [Integration and validation](0005-runtime-integration.md) |
| [#6](https://github.com/Mango03111/Mango-Infer/pull/6) | Request lifecycle correctness and bounded history | Implementation and validation complete; single-commit merge tracked in PR | [Lifecycle and benchmark](0006-runtime-correctness.md) |
| [#7](https://github.com/Mango03111/Mango-Infer/pull/7) | CPU scheduling plans and device execution | Implementation and validation complete; single-commit merge tracked in PR | [Scheduling, review and benchmark](0007-scheduler-planning.md) |
| [#8](https://github.com/Mango03111/Mango-Infer/pull/8) | Local prefix cache backends and shared KV pages | Completed; one commit delivered through PR | [Prefix reuse, review and performance](0008-local-prefix-cache.md) |
| [#9](https://github.com/Mango03111/Mango-Infer/pull/9) | KV capacity management, reclamation, preemption and recompute | Completed; one commit delivered through PR | [Capacity lifecycle and performance](0009-kv-lifecycle.md) |
| [#10](https://github.com/Mango03111/Mango-Infer/pull/10) | GPU metadata reuse and fused normalization execution | Completed; one commit delivered through PR | [Optimization decisions, review and ablations](0010-gpu-execution.md) |
| [#11](https://github.com/Mango03111/Mango-Infer/pull/11) | Sampling, synchronous/asynchronous streaming and ASGI service | Completed; one commit delivered through PR | [Contracts, review and measured overhead](0011-sampling-streaming.md) |
| [#12](https://github.com/Mango03111/Mango-Infer/pull/12) | Versioned delta streaming, readable terminal output and configurable writes | Completed; one commit delivered through PR | [Protocol, review and real HTTP comparison](0012-stream-output.md) |
| [#13](https://github.com/Mango03111/Mango-Infer/pull/13) | Standard text endpoints, messages, thinking and stop conditions | Completed; implementation and validation complete | [API, protocol and validation](0013-openai-serving.md) |
| [#16](https://github.com/Mango03111/Mango-Infer/pull/16) | Unified request logs and request-triggered online statistics | Completed; one commit delivered through PR | [Logging and serving statistics](0014-service-logging.md) |
| [#20](https://github.com/Mango03111/Mango-Infer/pull/20) | Service probes, request controls and bounded HTTP lifecycle | Completed; one commit merged | [Probes, controls and validation](0020-service-probes-http-controls.md) |
| [#21](https://github.com/Mango03111/Mango-Infer/pull/21) | Unified launch configuration and compatibility aliases | Merged | [Launch parameters and validation](0021-launch-parameter-foundation.md) |
| [#22](https://github.com/Mango03111/Mango-Infer/pull/22) | Parameterized Docker build and runtime | Completed through one commit | [Build, runtime and GPU validation](0022-parameterized-docker-runtime.md) |
| [#24](https://github.com/Mango03111/Mango-Infer/pull/24) | TP, PP and DP distributed execution | Implementation complete; PR #24 | [Distributed execution, validation and benchmark](0024-distributed-execution.md) |
| [#25](https://github.com/Mango03111/Mango-Infer/pull/25) | Stage 12 distributed performance matrix and correctness supplement | Draft; one-commit supplement | [Performance matrix and findings](../../../benchmarks/reports/pr-0024/README.md) |
| [#27](https://github.com/Mango03111/Mango-Infer/pull/27) | Fine-grained FP8 Linear backend for dense Qwen3 | One-commit implementation and RTX 4090 validation; NVFP4, MoE and distributed FP8 remain open | [Design, error analysis and benchmark](0027-fp8-quantization.md) |
| [#31](https://github.com/Mango03111/Mango-Infer/pull/31) | A100 single-GPU Qwen3-30B-A3B BF16 validation | Merged | [MoE fixes, execution modes and benchmark](0031-a100-moe-validation.md) |
| [#33](https://github.com/Mango03111/Mango-Infer/pull/33) | PP2 residual handoff and Decode CUDA Graph correctness | Merged | [Correctness, request lifecycle and benchmark](0033-pp2-output-correctness.md) |
| [#34](https://github.com/Mango03111/Mango-Infer/pull/34) | Compiled Prefill with PP2 Decode CUDA Graph | Merged | [Execution boundary, validation and benchmark](0034-pp2-compiled-prefill.md) |
| [#35](https://github.com/Mango03111/Mango-Infer/pull/35) | Rank-local TP and PP weights and KV cache | Merged | [Sharding, memory and generation](0035-rank-local-sharding.md) |
| [#36](https://github.com/Mango03111/Mango-Infer/pull/36) | Route online requests to data parallel replicas | Validated, awaiting review | [Routing, fault handling and HTTP performance](0036-online-dp-routing.md) |
| [#37](https://github.com/Mango03111/Mango-Infer/pull/37) | Terminate the model list response with a newline | Validated, awaiting review | [Raw response and terminal validation](0037-model-list-newline.md) |
| [#38](https://github.com/Mango03111/Mango-Infer/pull/38) | Select and validate native model architectures before loading weights | GPU validation | [Architecture registry and hardware comparisons](0038-model-architecture-registry.md) |
| [#39](https://github.com/Mango03111/Mango-Infer/pull/39) | Qwen3 native model adapters and checkpoint loading | Hardware validation | [Implementation and benchmark](0039-qwen3-model-adapter.md) |
| [#40](https://github.com/Mango03111/Mango-Infer/pull/40) | Single-GPU Qwen3.5 text inference, CUDA Graph Decode and compiled Prefill | Merged | [Numerical comparison, serving and benchmarks](0040-qwen35-hybrid-text.md) |
| [#41](https://github.com/Mango03111/Mango-Infer/pull/41) | Qwen3.5 hybrid prefix reuse, dynamic KV capacity and preemption recovery | Hardware validation, awaiting review | [Cache lifecycle and benchmarks](0041-hybrid-cache-lifecycle.md) |
