# End-to-end Engine benchmark

This benchmark measures the complete request path:

```text
Engine → EngineCore → Scheduler → Worker → SingleGPURuntime → output
```

Run it from the repository root on an available GPU. Set `MODEL_DIR` to a local
Qwen3 checkpoint; `CUDA_VISIBLE_DEVICES` selects the physical device and maps it
to `cuda:0` in the process:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
  python benchmarks/end_to_end/engine.py \
  --model $MODEL_DIR \
  --out benchmarks/reports/pr-0006/after-engine.json \
  --modes eager graph \
  --prompt-lengths 128 512 \
  --batch-sizes 1 4 \
  --output-tokens 32 \
  --warmup 1 --repeats 3
```

`CUDA_VISIBLE_DEVICES=0` makes the selected physical GPU appear as `cuda:0` inside
the process. The benchmark submits tokenized synthetic prompts through `Engine` so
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

## Single-GPU MoE checkpoint validation

With a local BF16 Qwen3-MoE checkpoint, select one GPU by its UUID and run:

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. \
  python benchmarks/end_to_end/moe_checkpoint.py \
  --model "$MODEL_DIR" --reference --out /tmp/moe-checkpoint.json
```

The report covers the reference logits, load time and memory, execution modes,
batching, prefix reuse, and KV pressure. The `triton` and `graph` modes use the
same experts, so their results show the effect of capture and replay. `graph-async`
adds asynchronous Decode, and `combined` also enables compiled Prefill.
`graph-no-gpu-metadata` isolates the effect of updating Decode metadata in place.
Capture timing includes warmup and the first replay for each batch size. MoE graph
modes capture batches of 1–4 tokens and record eager fallbacks for larger Decode
batches. See the [A100 validation record](../development/pull_requests/0031-a100-moe-validation.md)
for the workload and tested versions.

To check long prompts with chunked Prefill, set `--context-length` to cover the
longest prompt plus output and set `--token-budget` to the desired Prefill budget.
The fixed KV pool grows to fit the longest selected request at the largest selected
batch size. Select `--scenarios staggered` to test requests arriving on different
steps. Each trial checks request and result cleanup and records the free pages
after result release.

## Request lifecycle check

Run repeated requests in one Engine process and check terminal counters, retained
results, pending Decode work and KV reclamation after every request:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/end_to_end/lifecycle.py \
  --model $MODEL_DIR --mode graph \
  --requests 100 --history-limit 4 --output-tokens 3 \
  --out benchmarks/reports/pr-0006/after-lifecycle-graph.json
```

The check uses greedy generation and disables EOS for equal output lengths. It
retains at most four completed results, while active Worker/Runtime requests and
reserved KV pages must return to zero. GPU tensor allocations are sampled to
help distinguish fixed model/cache storage from request-history growth.

## Scheduling plan comparison

[PR #7](../development/pull_requests/0007-scheduler-planning.md) compares
CPU scheduling plans against the preceding single-device implementation with
identical `eager`, `graph` and `combined` workloads. Raw before/after data is in
[`../../benchmarks/reports/pr-0007/`](../../benchmarks/reports/pr-0007/). Both include simultaneous batches
and arrivals during execution. The scheduling change preserves the benchmark's
mode flags, counter definitions and timing boundaries.

## Prefix cache performance comparison

Run the cold, repeated-prefix and forked-prefix workloads in one Engine process:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/end_to_end/prefix.py \
  --model $MODEL_DIR \
  --out benchmarks/reports/pr-0008/after-prefix.json \
  --backends none hash radix --modes eager graph combined \
  --prompt-lengths 512 1024 --batch-sizes 1 4 \
  --output-tokens 32 --warmup 1 --repeats 3
```

Each trial clears prefixes first. Repeated and forked workloads seed a prior
request outside timing, with the fork replacing the last 256 prompt tokens.
Every trial fixes output length and records token hashes, Prefill work, saved
tokens, throughput, TTFT, final KV gauges and peak allocated tensor bytes. TTFT is
relative to the start of batch submission. Cache clear, seeds and initialization
are excluded from execution timing. The pool uses 32 blocks of 256 tokens, a
2048-token context and a maximum batch of 4.

For a preceding revision without prefix support, run the same script with
`--backends none` from that checkout. Compare the frozen baseline with all three
new backends, checking output identity, actual skipped work and page lifetime:

```bash
python benchmarks/end_to_end/compare_prefix.py \
  --before benchmarks/reports/pr-0008/before-prefix.json \
  --after benchmarks/reports/pr-0008/after-prefix.json \
  --out benchmarks/reports/pr-0008/comparison.json
```

[PR #8](../development/pull_requests/0008-local-prefix-cache.md) includes
the complete comparison. A cold cache has no Prefill reuse; use both cold and
warm results when assessing performance. Terminal requests release their page
references; when caching is enabled, free plus evictable pages equal the pool
size. Call `engine.clear_prefix_cache()` to release cold cached pages.


## KV capacity and preemption

`capacity.py` measures shared prefixes, different-prefix pressure and higher
priority arrivals with 5/6/32 KV blocks. It compares reserved and dynamic policies
in graph/combined modes with none/hash backends. Shared/priority requests use 513 input tokens; pressure requests use 256 tokens
to exercise page growth during Decode. Output length is 32 tokens, batch limit
is 4, block size 256 and token budget 1024.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/end_to_end/capacity.py \
  --model $MODEL_DIR \
  --out benchmarks/reports/pr-0009/after-capacity.json \
  --policies reserved dynamic --modes graph combined --blocks 5 6 32 \
  --backends none hash --warmup 1 --repeats 3
```

For an older revision, run the same file from its clean checkout using
`--policies reserved`. Initialization, seed requests and result decoding are
outside synchronized timing. Greedy output length is fixed and EOS disabled.
Raw data includes output hashes, TTFT, completion latency, mean inter-token gap,
priority TTFT, queue waiting, preemptions, recomputation and final KV gauges.
The slowest completion among four requests is reported without claiming p99.

```bash
python benchmarks/end_to_end/compare_capacity.py \
  --before benchmarks/reports/pr-0009/before-capacity.json \
  --after benchmarks/reports/pr-0009/after-capacity.json \
  --out benchmarks/reports/pr-0009/comparison.json
```

The comparison rejects mismatched environments, outputs, workload coverage,
missing computation, timing inconsistencies and live-page leaks.
[PR #9](../development/pull_requests/0009-kv-lifecycle.md) records the
before/after results, including recomputation costs and unchanged workloads.

## Execution fusion and metadata comparison

`execution.py` separates first-workload costs from steady execution and measures
per-request TTFT, TPOT, completion latency, output throughput and allocated tensor
memory. It uses 64 KV blocks, 256-token pages, context 2048 and token budget 1024.
Graph capture timings include two warm forwards, capture and the first replay.
They are not pure CUDA API capture timings. Cold trials reuse any graphs and
compiler caches created by earlier workloads in the same mode; disk JIT caches
are retained.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/end_to_end/execution.py \
  --model $MODEL_DIR --variant all \
  --modes eager flash fast graph compile combined --warmup 1 --repeats 5 \
  --out /tmp/after-execution.json
```

For a matched baseline, copy this exact script outside the repository and run
`--variant baseline` from a clean checkout of the preceding revision. The
baseline script ignores feature fields absent from the older `EngineArgs`.
Compare all 36 workloads using:

```bash
python benchmarks/end_to_end/compare_execution.py \
  --before /tmp/before-execution.json --after /tmp/after-execution.json \
  --out /tmp/comparison.json
```

Run separate `--variant no_gpu_metadata`, `--variant no_fused_norm_rope` and
`--variant no_fused_add_norm` processes for individual ablations. The default
modes for these runs are `fast graph combined`; all other settings must match.
The records include source and benchmark SHA-256 fingerprints, software versions,
output hashes, actual computation and terminal resource gauges. The comparator
validates coverage, timing arithmetic, medians, token intervals, work and KV
reclamation before producing a comparison.

[PR #10](../development/pull_requests/0010-gpu-execution.md) provides the
complete retained/rejected decision log and benchmark results. The raw records
are under [`../../benchmarks/reports/pr-0010/`](../../benchmarks/reports/pr-0010/).

## Sampling and streaming overhead

`streaming.py` compares offline generation, synchronous streaming, AsyncEngine
and in-process ASGI streaming for the same templated Chinese prompt and fixed
32-token outputs. Both greedy and seeded filtered policies are measured. Default
modes are graph/combined, with one initial trial, one warmup and five timed
repeats. Initialization is excluded. Stream timing includes per-update decoding
and consumer handling; ASGI timing also includes JSON/NDJSON, without TCP or HTTP
parser costs. The output token/text hashes must match offline for each policy.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/end_to_end/streaming.py \
  --model $MODEL_DIR --out /tmp/streaming.json
```

To check regressions on the existing greedy path, run the identical
`execution.py --variant all --modes eager flash fast graph compile combined`
from the clean preceding checkout and the new checkout. Both must retain the
preceding optimization flags. Do not use `--variant baseline`, which disables
features already present in the preceding implementation.

```bash
PYTHONPATH=. python benchmarks/end_to_end/compare_sampling.py \
  --before /tmp/before-execution.json --after /tmp/after-execution.json \
  --interfaces /tmp/streaming.json --out /tmp/comparison.json
```

The check verifies environment, workload, output, actual work, timing arithmetic,
medians, KV reclamation and common current-source fingerprints. New interface
costs are compared with current offline generation, rather than fabricating an
older streaming baseline. [PR #11](../development/pull_requests/0011-sampling-streaming.md)
records all results and the real HTTP smoke separately.

## Native streaming over real HTTP

`serving.py` starts a temporary single-worker Uvicorn server from `--repo` on an
unused localhost port. It uses FlashAttention, fast operators, CUDA Graphs and
async decode, with prefix caching disabled. It does not stop an existing service.
It also checks full JSON against seeded streams, simultaneous clients and socket
cancellation before measuring serial requests. The benchmark-only profiling
route measures tokenizer decode time and server process CPU; it is not exposed
by the production app. Timing includes real HTTP and client reconstruction;
body bytes exclude HTTP headers and transfer framing.

Run the **same harness file** against a clean baseline checkout and the candidate
checkout, in before/after/after/before order. Reverse candidate case order on the
second pass. For example, replace `/tmp/mango-serving-baseline` with a clean
checkout of the previous master revision:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python benchmarks/end_to_end/serving.py \
  --repo /tmp/mango-serving-baseline --model $MODEL_DIR \
  --cases baseline --out /tmp/before-a.json
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python benchmarks/end_to_end/serving.py \
  --repo . --model $MODEL_DIR \
  --cases delta:1 delta:4 delta:8 legacy:1 --out /tmp/after-a.json
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python benchmarks/end_to_end/serving.py \
  --repo . --model $MODEL_DIR \
  --cases legacy:1 delta:8 delta:4 delta:1 --out /tmp/after-b.json
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python benchmarks/end_to_end/serving.py \
  --repo /tmp/mango-serving-baseline --model $MODEL_DIR \
  --cases baseline --out /tmp/before-b.json
PYTHONPATH=. python benchmarks/end_to_end/compare_serving.py \
  --baseline /tmp/before-a.json /tmp/before-b.json \
  --candidate /tmp/after-a.json /tmp/after-b.json \
  --baseline-root /tmp/mango-serving-baseline --candidate-root . --out /tmp/summary.json
```

Defaults are prompt repetitions 1/32 (actual token counts are recorded), output
32/256/512, one excluded warmup and five timed repeats per case and process.
Model EOS is ignored for equal work. The comparator checks source/harness hashes,
software/runtime environment, case and sample coverage, matching output hashes,
terminal counts and KV reclamation before reporting medians. Raw reports retain
warmups, startup and both actual Git revisions, even when candidate source is
measured before its final documentation commit. Verify that the committed source
hash matches the measured candidate hash.

The tool snapshots submitted requests on an existing localhost:8003 service,
if available, and refuses results when its count changes. This only detects
traffic on that service: inspect GPU processes separately for other users.
Use a dedicated GPU for measurements. This minimal serial benchmark does not
measure offered load, concurrent capacity, WAN behavior or latency percentiles;
the broader online benchmark remains a later stage.

## Standard text API comparison

`openai.py` starts an isolated service and compares native `/generate` with
`/v1/chat/completions` complete and SSE responses using the same prompt and greedy
length. It checks equal visible text between standard complete JSON and standard SSE, and records
wall time, first SSE byte, response bytes and event count. The native endpoint is a
latency/transport reference; its default chat-template thinking behavior can differ
from the explicit `thinking:false` standard request:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
  python benchmarks/end_to_end/openai.py \
  --model $MODEL_DIR --tokens 32 --repeats 3 \
  --out /tmp/mango-openai-10.2.json
```

This is an adapter overhead smoke test, not a throughput claim. It measures isolated
serial requests and excludes model startup from each request. Use the same GPU and
quiet workload when comparing revisions.
