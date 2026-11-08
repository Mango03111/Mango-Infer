# PR #2 — Single GPU runtime execution

- PR: https://github.com/Mango03111/Mango-Infer/pull/2
- Branch: `feature/runtime-execution`
- Target: `master`
- Baseline: `15cf43ff1c96ad155f564b605f733c9a3e36f166`
- Status: implementation and validation complete; merge state is recorded in GitHub.
- Final commit: `feat: complete single GPU runtime execution`
- Merge strategy: one feature commit, followed by a merge commit. GitHub is the authority for merge status.

## Problem and behavior

Previously, model generation used the Transformers generation loop while paged
KV storage, batching and optimization helpers existed independently. Native
execution now controls the model forward, prefill, decode, sampling and KV lifetime.
Transformers still loads the checkpoint and provides the numerical reference.
The reference path remains available.

## Implemented features

- Dense Qwen3 with default RoPE, grouped-query attention and tied output embeddings.
- Loaded Q/K/V and gate/up weights are fused into projections; missing checkpoint
  weights and incompatible tensor shapes are rejected by the loader.
- Explicit prefill/decode execution, per-request positions and cached-token counts.
- Tensor-backed page pool, request block tables, slot mapping, incremental page
  growth and release on EOS, length limit, cancellation or execution failure.
- Continuous request admission, chunked prefill and decode-first scheduling.
  The token budget counts tokens computed in the current step, not all history.
- A portable SDPA correctness backend and direct paged FlashAttention execution.
- Optional FlashInfer normalization and activation operators.
- Optional full-graph, dynamically compiled prefill; Inductor's own CUDA Graph
  mode is disabled so that explicit decode graphs own capture and replay.
- Decode CUDA Graphs cached by exact active batch size, with static tensor
  addresses and updated IDs, positions, lengths, slots and block tables.
- Optional greedy asynchronous decode: GPU output IDs feed the next step before
  CPU postprocessing, using pinned memory, a copy stream and completion events.
- Per-request timing, execution counters, model tests and an offline example.

## Execution and ownership

```text
request tokens → admission → prefill chunks → first sampled token
                                      ↓
                    decode batch → sample → stop or continue
                                      ↓
                            release request pages
```

`SingleGPURuntime` owns request state, admission, reservations and scheduling.
`NativeQwen3` executes loaded model parameters. `PagedKVCache` owns physical
storage and logical allocation. Attention receives explicit page tables and slot
mappings. No Transformers cache or `generate()` call is used by the native loop.

Admission reserves each active request's worst-case page demand, while physical
pages grow only as tokens are computed. This bounded policy guarantees progress
without implementing eviction or recomputation. Over-capacity requests are rejected
before execution; requests that fit individually can queue until reservations free.

Chunked prefill and decode use bottom-right causal alignment. Partial prefill chunks
write KV but do not emit completion tokens. Prefill produces the first completion;
subsequent decode steps consume the last completion token at its logical position.

## Optimization correctness details

Attention declares writes to the entire KV pool in its custom-operator schema.
This is essential for preserving externally visible KV writes under compilation;
per-layer views created inside the compiled graph initially lost those side effects.
Model-level compiled-prefill/decode regression tests cover this failure mode.

Decode capture warms kernels on a side stream, captures exact batch sizes and
replays only after updating static inputs. No padded rows can write retired pages.
The first use of a new batch size can incur capture overhead.

Asynchronous lookahead is restricted to stable greedy batches, with no waiting
requests and enough remaining output budget. Copies use independent token buffers.
If a prior token reaches EOS or a length limit, outstanding work is fenced before
releasing pages. Finished-request outputs from an already submitted step are ignored.
Waiting requests and membership changes drain the pending step before rescheduling.

## Correctness validation

Validation results: 33 CPU unit tests passed; 11 GPU integration tests passed. Compilation and diff checks passed.

CPU tests cover paged logits versus full-context recomputation, decode across page
boundaries, partial prefill, heterogeneous prompt/output lengths, dynamic arrivals,
request queuing under page limits, token budgets, EOS, cancellation, failures,
page isolation, page growth and incomplete checkpoints.

GPU integration tests use the actual Qwen3-0.6B checkpoint on physical GPU 2 and
cover SDPA, FlashAttention, fast operators, CUDA Graph, compilation and the combined
mode. They compare greedy outputs to independent Transformers generation and test
chunking across a physical page and EOS/membership transitions.

Commands:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python -m pytest -q tests/unit
CUDA_VISIBLE_DEVICES=2 MANGO_GPU_TESTS=1 PYTHONPATH=. \
  python -m pytest -q tests/integration/test_runtime_gpu.py
python -m compileall -q mango tests examples benchmarks
git diff --check
```

## Benchmark methodology

See [benchmark instructions](../../../benchmarks/end_to_end/README.md).
The matrix uses Qwen3-0.6B, float16, one RTX 4090, prompt lengths 128/512,
batch sizes 1/4 and 32 generated tokens per request. Each mode has two warmup
iterations and three measured iterations; table values are medians. EOS is disabled
and prompt IDs are identical across modes. This workload measures warm batch latency
and throughput; it does not represent a network server or natural chat quality.

The reference is the existing model's Transformers generation implementation.
For measurement it receives a timing streamer; its batched case uses the underlying
model API because the original frontend supported one request only. The reference
was present at the baseline revision; new native code is not used for those forwards.

The record reports first-batch-token TTFT, decode-round TPOT, E2E elapsed time,
total output-token throughput and peak PyTorch allocated memory. Initialization and
warmup are separate, and existing compilation caches can affect warmup cost. GPU
0/1 were occupied by other services; these tests only use physical GPU 2. Shared host
CPU and thermal state are not controlled, so results are local measurements.

## Benchmark results

[Raw trials and environment](../../../benchmarks/reports/pr-0002/runtime.json).

Measured source SHA-256: `57c2a126b2ab399a4bb44ab7033acd9d587a49773967ba19c878d94e3acf0879`. The experiment was run before branch consolidation; this fingerprint, rather than the temporary commit ID in the JSON, identifies the measured code.

All 28 configurations and 84 measured trials produced output-token hashes identical to the reference for the same workload.

| Prompt tokens | Batch | Mode | TTFT (ms) | TPOT (ms) | E2E (ms) | Output tok/s | Peak allocated MiB |
|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 1 | reference | 30.51 | 28.04 | 900.09 | 35.55 | 1163.9 |
| 128 | 1 | native-sdpa | 37.77 | 37.24 | 1192.19 | 26.84 | 2609.1 |
| 128 | 1 | native-flash | 33.01 | 29.36 | 943.19 | 33.93 | 2608.6 |
| 128 | 1 | native-fast | 29.22 | 24.57 | 790.81 | 40.47 | 2608.6 |
| 128 | 1 | native-graph | 28.80 | 2.63 | 110.28 | 290.17 | 2617.0 |
| 128 | 1 | native-compile | 32.53 | 24.67 | 797.03 | 40.15 | 2604.5 |
| 128 | 1 | native-combined | 32.07 | 2.60 | 112.58 | 284.24 | 2612.9 |
| 128 | 4 | reference | 29.99 | 28.45 | 913.59 | 140.11 | 1223.3 |
| 128 | 4 | native-sdpa | 59.67 | 61.85 | 1977.94 | 64.71 | 2630.7 |
| 128 | 4 | native-flash | 33.39 | 30.33 | 973.55 | 131.48 | 2630.7 |
| 128 | 4 | native-fast | 29.67 | 26.77 | 859.52 | 148.92 | 2628.7 |
| 128 | 4 | native-graph | 29.49 | 2.93 | 120.27 | 1064.28 | 2637.9 |
| 128 | 4 | native-compile | 32.68 | 26.53 | 854.91 | 149.72 | 2612.5 |
| 128 | 4 | native-combined | 32.21 | 2.88 | 121.50 | 1053.54 | 2621.8 |
| 512 | 1 | reference | 30.97 | 28.51 | 914.75 | 34.98 | 1230.8 |
| 512 | 1 | native-sdpa | 38.20 | 37.45 | 1199.10 | 26.69 | 2633.4 |
| 512 | 1 | native-flash | 33.14 | 29.41 | 944.73 | 33.87 | 2630.7 |
| 512 | 1 | native-fast | 29.67 | 24.68 | 794.83 | 40.26 | 2628.7 |
| 512 | 1 | native-graph | 29.16 | 2.65 | 111.39 | 287.29 | 2637.1 |
| 512 | 1 | native-compile | 32.70 | 24.66 | 797.00 | 40.15 | 2612.5 |
| 512 | 1 | native-combined | 32.27 | 2.61 | 113.43 | 282.12 | 2620.9 |
| 512 | 4 | reference | 30.53 | 28.58 | 916.43 | 139.67 | 1422.1 |
| 512 | 4 | native-sdpa | 63.23 | 61.72 | 1976.16 | 64.77 | 2706.1 |
| 512 | 4 | native-flash | 36.45 | 29.98 | 967.85 | 132.25 | 2706.1 |
| 512 | 4 | native-fast | 32.26 | 26.55 | 855.72 | 149.58 | 2706.1 |
| 512 | 4 | native-graph | 32.19 | 3.11 | 128.51 | 996.05 | 2715.4 |
| 512 | 4 | native-compile | 35.59 | 26.35 | 852.35 | 150.17 | 2641.7 |
| 512 | 4 | native-combined | 35.64 | 3.08 | 130.78 | 978.75 | 2651.0 |

Graph-enabled execution improved throughput in all four cases. The combined mode did not beat the graph-only mode in this matrix. Compiled prefill did not improve measured TTFT, and the SDPA gather path was slower than the reference. These are measured outcomes, not a guarantee for other models, loads or software versions.

Native peak memory was higher because it retains reference weights, fused projections and a fixed page pool. Initialization and warmup durations are available per configuration in the raw JSON; compilation and graph capture are excluded from the main latency/throughput table.

- Prompt 128, batch 1: graph throughput 8.16× reference.
- Prompt 128, batch 4: graph throughput 7.60× reference.
- Prompt 512, batch 1: graph throughput 8.21× reference.
- Prompt 512, batch 4: graph throughput 7.13× reference.

## Run a model

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python examples/offline/generate.py \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph \
  --prompt '请用一句话解释 KV Cache。' --max-new-tokens 128
```

Add `--compile-prefill --async-decode` for the combined mode. Without warmup,
first-use compilation and graph capture are included in the observed run time.
Qwen3's tokenizer chat template is applied; its default thinking behavior is retained.

## Limits and next stage

- Single device, dense Qwen3, full attention and default RoPE only.
- Native sampling currently supports greedy and temperature sampling.
- Async lookahead currently requires greedy decoding; other sampling uses sync execution.
- Paged FlashAttention requires half precision and block sizes divisible by 256.
- SDPA gathers pages for correctness and is not intended as the fastest GPU path.
- No cross-request prefix sharing, preemption, eviction or multi-device execution.
- Exact-size graph caching may consume additional memory and capture time for new batch sizes.
- Fused projections coexist with the loaded reference model's weights; the first
  implementation trades additional memory for reuse of the validated loader/reference.
- Completed request objects remain available for callers to inspect; a long-running
  serving frontend must define output-history retention in the control-plane stage.
- No EngineCore/Executor/Worker refactor or complete serving CLI is included here.
- The current FlashInfer environment reports a cubin-wheel version mismatch and
  falls back to on-demand compatible kernels. The tested package versions are recorded.
