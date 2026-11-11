# End-to-end Engine benchmark

This benchmark measures the complete request path:

```text
Engine → EngineCore → Scheduler → Worker → SingleGPURuntime → output
```

Run it from the repository root on a free GPU:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/engine.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0006/after-engine.json \
  --modes eager graph \
  --prompt-lengths 128 512 \
  --batch-sizes 1 4 \
  --output-tokens 32 \
  --warmup 1 --repeats 3
```

`CUDA_VISIBLE_DEVICES=2` makes physical GPU 2 appear as `cuda:0` inside the
process. The benchmark submits tokenized synthetic prompts through `Engine` so
that prompt length and batching are controlled. The `single` scenario uses batch
size 1. `batch` submits all requests together; `staggered` adds a request every
`--arrival-interval-steps` control steps (default 2), including during execution of
previous requests. Both scenarios run by default for larger batches; select
`--scenarios batch` to compare with older simultaneous-batch measurements.
Arrivals are step based, not a wall-clock Poisson workload.

Each record contains initialization time, median end-to-end latency, throughput,
control-step count, prefill/decode token counts and an output-token SHA-256 hash.
The benchmark synchronizes the device before and after the measured request
loop. Model initialization, warmup, output decoding/hashing and result release are
outside that loop. EOS is disabled for fixed output lengths. Counters are trial
deltas; active-request/KV metrics are final gauges. Per-request TTFT and arrival
steps are also recorded. Warmup runs are excluded from the reported medians.
Use the same model, device, software environment and flags when comparing records.

Modes:

- `eager`: SDPA execution;
- `flash`: paged FlashAttention;
- `fast`: FlashAttention plus optional fast operators;
- `graph`: FlashAttention with decode CUDA Graphs;
- `compile`: FlashAttention, fast operators and compiled prefill;
- `combined`: compiled prefill, CUDA Graphs and asynchronous decode.

The graph and combined modes require compatible CUDA dependencies and a
FlashAttention-compatible block size. The benchmark is a local single-device
measurement; it is not a network-serving latency percentile benchmark.

## Request lifecycle check

Run repeated requests in one Engine process and check terminal counters, retained
results, pending Decode work and KV reclamation after every request:

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/lifecycle.py \
  --model /home/antl/llm_model/Qwen3-0.6B --mode graph \
  --requests 100 --history-limit 4 --output-tokens 3 \
  --out benchmarks/reports/pr-0006/after-lifecycle-graph.json
```

The check uses greedy generation and disables EOS for equal output lengths. It
retains at most four completed results, while active Worker/Runtime requests and
reserved KV pages must return to zero. GPU tensor allocations are sampled to
help distinguish fixed model/cache storage from request-history growth.

## Scheduling plan comparison

[PR #7](../../docs/development/pull_requests/0007-scheduler-planning.md) compares
CPU scheduling plans against the preceding single-device implementation with
identical `eager`, `graph` and `combined` workloads. Raw before/after data is in
[`../reports/pr-0007/`](../reports/pr-0007/). Both include simultaneous batches
and arrivals during execution. The scheduling change preserves the benchmark's
mode flags, counter definitions and timing boundaries.
