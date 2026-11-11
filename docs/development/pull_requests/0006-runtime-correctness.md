# PR #6 — Single-GPU request lifecycle correctness

- PR: https://github.com/Mango03111/Mango-Infer/pull/6
- Branch: `feature/runtime-correctness`
- Target: `master`
- Baseline: `cccd7c6`
- Status: implementation and validation complete; merge state and final commit are indexed by PR #6.
- Delivery: one final feature commit on the branch, fast-forwarded as one commit on `master`.

## Problem and resulting behavior

A completed Runtime request remained in the Worker request map. Each later step
emitted its completion again, and EngineCore counted those terminal events again.
Worker, Runtime and Scheduler also retained every request indefinitely. On the
baseline, 100 sequential requests with three output tokens produced a completion
counter of **14950**, with 100 retained Worker and Runtime requests.

Terminal requests now leave active state promptly. Completed output history is
bounded, duplicate and delayed events are ignored, and cancellation, failure,
EOS, output-length completion and shutdown release the associated KV blocks.

## Implemented changes

- Worker stores Runtime request references, emits a terminal event once and
  removes the request after reporting it. It immediately forgets redundant
  Runtime result history after delivery or cancellation.
- Scheduler separates active requests from a bounded ordered terminal-result
  history. Its default retention limit is 128 and never evicts active requests.
  Cancelling waiting work removes stale queue entries.
- `EngineArgs.max_completed_requests`, the CLI `--max-completed-requests` option
  and `RuntimeConfig.max_completed_requests` configure result retention.
- `Engine.release(request_id)` discards a consumed terminal result. Direct Runtime
  users can retain returned objects and call `forget()` after completion.
- `run()` returns references to requests active at invocation, so result objects
  remain available even if a batch exceeds the retained-history limit. Querying
  an evicted or explicitly released result by ID raises `KeyError`.
- EngineCore applies results only to active requests, filters duplicate events
  before returning them, and counts success, cancellation and failure exactly
  once. A failure result without an error message still counts as failure.
- Dispatch/admission exceptions now enter the same cleanup path as execution
  failures, including previously admitted and still-waiting requests. Failed
  cancellation closes the executor; secondary cleanup errors preserve the
  original execution exception.
- Async Decode cancellation and EOS clear the final pending ticket after fencing
  GPU work, preventing ticket references from outliving terminal requests.
- Runtime-generated IDs use a monotonic counter rather than retained-map length.
  Repeated close and cancellation operations are idempotent for retained results.
- Empty injected Schedulers are respected instead of being replaced because of
  their zero length. Nonfinite temperatures are rejected at request validation.

## Benchmark changes

- `fast` now uses paged FlashAttention and fast operators; `compile` additionally
  enables compiled Prefill. These configurations match the direct Runtime modes.
- `single` runs one request, `batch` submits all requests together, and `staggered`
  adds requests during an existing execution loop. The old multi-request label
  `continuous` actually represented simultaneous batch submission.
- Device synchronization brackets request execution. Initialization, warmup,
  output decoding/hashing and result release are excluded from execution timing.
- Greedy output length is fixed by disabling EOS in benchmark-only setup.
- Per-trial counter deltas exclude prior work. Final request/KV gauges, per-request
  TTFT, arrival steps, source fingerprint and environment information are recorded.
- Trials verify completion accounting and release consumed result history.
- A separate lifecycle benchmark checks every terminal state after sequential
  submissions, sampling GPU tensor allocations and retained state every ten runs.

## Reproduction

Run commands from the repository root. Physical GPU 2 is mapped to `cuda:0`.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q

CUDA_VISIBLE_DEVICES=2 MANGO_GPU_TESTS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q --disable-warnings

PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python \
  -m compileall -q mango tests benchmarks

git diff --check
```

Performance and overlapping-arrival benchmark:

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/engine.py \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --out benchmarks/reports/pr-0006/after-engine.json \
  --modes eager graph --prompt-lengths 128 512 --batch-sizes 1 4 \
  --output-tokens 32 --warmup 1 --repeats 3
```

Lifecycle check, repeated for `eager` and `graph`:

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/lifecycle.py \
  --model /home/antl/llm_model/Qwen3-0.6B --mode graph \
  --requests 100 --history-limit 4 --output-tokens 3 \
  --out benchmarks/reports/pr-0006/after-lifecycle-graph.json
```

Corrected mode smoke check:

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/engine.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0006/mode-smoke.json \
  --modes fast compile combined --prompt-lengths 16 --batch-sizes 1 2 \
  --scenarios batch --output-tokens 4 --warmup 1 --repeats 1
```

The baseline performance command used the same model, device, prompt lengths,
batch sizes, output length, warmup and repeats on `cccd7c6`. Its benchmark only
supported simultaneous submissions. Baseline lifecycle data used that revision's
public Engine API to submit `(1, 2, 3)`, wait for three output tokens and sample
metrics every ten requests, for 100 sequential requests. EOS was disabled in
that lifecycle probe; its original default history policy was unbounded.

## Validation

- CPU suite: **64 passed, 20 skipped**; skipped tests require explicit GPU opt-in.
- Full suite with GPU opt-in: **83 passed, 1 skipped**. The skipped CPU-only
  Graph-availability test is covered by actual GPU tests in this run.
- GPU numerical tests cover SDPA, FlashAttention, fast operators, CUDA Graph,
  compiled Prefill and combined asynchronous execution against reference tokens.
- Eager, Graph and asynchronous Graph each complete 100 sequential requests with
  exact reference tokens, exact counters and full KV reclamation after every run.
- Async EOS lookahead, pending cancellation and shutdown leave no pending ticket.
- CPU fault injection covers Prefill/Decode failure, admission failure with queued
  work, failed cancellation, secondary close failure, duplicate/evicted events,
  history smaller than a batch, repeated close and explicit result release.
- Unified CLI with `--max-completed-requests 4 --max-new-tokens 8 --json`
  successfully loads the chat template and emits eight tokens with terminal
  Worker/Runtime state cleared and all KV pages reclaimed.
- Compile checks and whitespace checks pass. Ruff passes on all changed Python
  files. Four existing lint findings in unchanged files remain outside this PR.

## Lifecycle comparison

Hardware: NVIDIA GeForce RTX 4090, physical GPU 2. Model: local Qwen3-0.6B.
Each row samples the state after 100 sequential requests with three output tokens.

| Metric | Baseline | Fixed eager | Fixed Graph |
|---|---:|---:|---:|
| Submitted requests | 100 | 100 | 100 |
| Completed requests | 14950 | 100 | 100 |
| Worker retained requests | 100 | 0 | 0 |
| Runtime active requests | 100, including finished history | 0 | 0 |
| Control-plane retained results | 100 | 4 | 4 |
| Unfinished requests | 0 | 0 | 0 |
| Free KV blocks | 8 / 8 | 8 / 8 | 8 / 8 |
| Reserved KV blocks | 0 | 0 | 0 |

The baseline's `runtime.requests` combined active work and finished history; the
fixed map contains active work only. The baseline already reclaimed KV pages in
normal generation. This change repairs event accounting and retained Python
state, and verifies cleanup across additional terminal paths. Eager allocated
GPU tensor memory after 100 runs is unchanged at 1929.26 MiB; fixed Graph is
1937.68 MiB due to persistent Graph buffers. This does not claim GPU-memory savings
from removing Python request history.

## Performance comparison

Median generated tokens/s, one warmup and three measured trials, 32 output tokens
per request. Compare simultaneous batches only; identical output hashes were
verified for every corresponding workload before and after the change. The old
benchmark respected EOS; none of these measured baseline outputs stopped early,
so token counts match the fixed-length updated workload.

| Mode | Prompt tokens | Batch | Before tok/s | After tok/s | Change |
|---|---:|---:|---:|---:|---:|
| eager | 128 | 1 | 28.12 | 27.05 | -3.79% |
| eager | 128 | 4 | 68.17 | 65.51 | -3.90% |
| eager | 512 | 1 | 28.14 | 27.05 | -3.88% |
| eager | 512 | 4 | 60.08 | 57.82 | -3.76% |
| graph | 128 | 1 | 288.51 | 286.75 | -0.61% |
| graph | 128 | 4 | 1043.89 | 1043.68 | -0.02% |
| graph | 512 | 1 | 283.65 | 286.16 | +0.88% |
| graph | 512 | 4 | 506.06 | 506.41 | +0.07% |

The final local comparison measures eager throughput roughly 3.8–3.9% below
the baseline, while Graph changes range from −0.6% to +0.9%. These are observed
results from three trials, without isolating host-load or GPU-clock effects.
This correctness stage makes no speedup claim; a dedicated performance study
would be needed to attribute the differences. Staggered arrivals have a different active
batch profile and should not be compared directly with simultaneous batches.

## Raw data

All data is stored under [`benchmarks/reports/pr-0006/`](../../../benchmarks/reports/pr-0006/):

- `before-engine.json`: unchanged baseline simultaneous-batch measurements.
- `after-engine.json`: corrected single, simultaneous and staggered workloads.
- `before-lifecycle.json`: baseline counter/history-growth reproduction.
- `after-lifecycle-eager.json`: fixed eager 100-request lifecycle snapshots.
- `after-lifecycle-graph.json`: fixed Graph 100-request lifecycle snapshots.
- `mode-smoke.json`: execution checks for corrected fast/compile/combined modes.
- `cli-smoke.json`: unified CLI output and terminal resource counters.

Updated benchmark files record the development revision, dirty-worktree flag and
measured source fingerprint rather than claiming that the draft revision alone
identifies the final source. PR #6 indexes the final submitted implementation.

## Limits

- The history limit bounds completed result count, not total application memory.
  Caller-owned references and active queues remain the caller's responsibility.
- Custom request IDs must stay unique across the executor's lifetime; no
  unbounded set of historical IDs is retained to deduplicate reused IDs.
- Arrival spacing is measured in control steps, not real-time request rates.
- This stage leaves scheduling policy, prefix reuse, capacity/preemption and
  multi-device execution for their separately planned phases.
