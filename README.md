# Mango-Infer

Mango-Infer is a research inference framework for prefill/decode disaggregation,
KV-cache movement, and data-center optical-network scheduling.

The repository is being built incrementally from a single-card Qwen3 baseline.
See [ARCHITECTURE_PLAN.md](ARCHITECTURE_PLAN.md) for the architecture and
development phases.

## Development

The supported development interpreter is Python 3.12. A local environment can
run the package directly from the repository:

```bash
python -m mango.entrypoints.cli --help
```

Run the Phase 0 checks with:

```bash
PYTHONPATH=. python -m pytest
PYTHONPATH=. python -m compileall -q mango tests
```

Development conventions are documented in
[`docs/development/README.md`](docs/development/README.md).

## Unified Engine CLI

The public Engine path loads the model, applies the chat template, runs the
control plane and prints output with runtime metrics:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda:0 --prompt '请解释 KV Cache。' --max-new-tokens 32
```

Add `--json` for machine-readable output. The end-to-end benchmark is documented
in [`benchmarks/end_to_end/README.md`](benchmarks/end_to_end/README.md).

## Request results and cleanup

Finished, cancelled and failed requests leave active Worker/Runtime state as soon
as their terminal event is handled. Terminal events are counted once and release request references to KV pages.
With prefix caching enabled, complete reusable pages remain cached until eviction
or explicit clearing; otherwise pages return to the free pool immediately. The control plane retains the newest 128 results by default;
set `EngineArgs(max_completed_requests=...)` or `--max-completed-requests` to change
the limit. Once evicted, an old result raises `KeyError` when queried.

Consume results and optionally release their retained history explicitly:

```python
request_id = engine.submit("请解释 KV Cache。", max_new_tokens=32)
request = engine.wait(request_id)
output = engine.output(request_id)
engine.release(request_id)
```

`release()` requires a terminal request. `Engine.run()` returns references to the
requests active at the start of that invocation, including when the run exceeds
the history limit. Keep those references or increase the limit before querying
large completed batches by ID. Direct Runtime users can retain the objects from
`add_request()`/`run()` and call `forget()` on completed results. Custom executor
request IDs must stay unique for their lifetime, including delayed events.

## CPU scheduling plans

EngineCore obtains a tensor-free `SchedulingSnapshot`, asks Scheduler for an
immutable `SchedulePlan`, and passes that plan to `Executor.execute(plan)`.
Plans describe admissions, per-request Prefill/Decode token counts, priorities,
page demand and asynchronous Decode dependencies. Runtime validates plans and
owns physical KV allocation, kernels, sampling and GPU fences.

The default FIFO policy reserves worst-case KV capacity, schedules Decode first
and chunks Prefill within the remaining token budget. A plan can contain both
phases; they execute as separate kernel batches on one device. Use a different
CPU policy without changing model execution:

```python
from mango.control import PriorityPolicy, Scheduler
from mango.engine import Engine, EngineArgs

engine = Engine.from_pretrained(
    EngineArgs(model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0"),
    scheduler=Scheduler(policy=PriorityPolicy()),
)
try:
    low = engine.submit("请解释 Prefill。", max_new_tokens=32)
    high = engine.submit("请解释 Decode。", max_new_tokens=32, priority=10)
    engine.run()
    print(engine.output(high).text)
finally:
    engine.close()
```

Higher numeric priority applies to waiting admissions, with FIFO ties. Already
admitted work keeps its reservation. This single-threaded control loop supports
submissions and cancellation between steps. An outdated or replayed plan is
rejected before KV allocation; a live queue with no executable plan raises an
explicit error rather than spinning.

[PR #7 scheduling contracts, review and benchmark](docs/development/pull_requests/0007-scheduler-planning.md)
documents policy customization and validation.

## Local prefix reuse

Enable `--prefix-backend hash` or `--prefix-backend radix`, or configure
`EngineArgs(prefix_backend="hash")`. The default `none` keeps uncached behavior.
Both backends reuse complete KV blocks within one Engine process. Short prompts
may have zero hits: with block size 256, a 512-token prompt can reuse 256 tokens,
while a 513-token prompt can reuse 512. At least the final prompt token is
recomputed to reconstruct logits.

```python
from mango.engine import Engine, EngineArgs

engine = Engine.from_pretrained(EngineArgs(
    model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0", prefix_backend="hash",
))
try:
    prompt = "请解释这段内容：" + "KV Cache 保存已经计算的 Key 和 Value。" * 80
    for _ in range(2):
        print(engine.generate(prompt, max_new_tokens=32).text)
        print(engine.metrics["prefix_hit_tokens"], engine.metrics["saved_prefill_tokens"])
    engine.clear_prefix_cache()
finally:
    engine.close()
```

Request references protect shared pages during generation and cancellation.
Unreferenced full pages stay cached and may be evicted under capacity pressure.
`prefix_hit_ratio` is the reused-token count divided by admitted prompt tokens.
After all requests finish, free pages plus `prefix_evictable_blocks` equal the
pool size; clearing the cache returns all unreferenced pages to FREE. The tensor
pool remains preallocated. Starting a new process creates an empty cache.

[PR #8 features, review and before/after benchmark](docs/development/pull_requests/0008-local-prefix-cache.md)
records the implementation and performance limits.

## KV capacity and preemption

Use `--kv-policy dynamic --capacity-action preempt` to allocate pages as requests
advance, share existing prefix pages and recover from capacity pressure by
recomputing preempted requests. Higher priority requests can preempt lower
priority work; already emitted tokens are preserved. `queue` and `reject` use
conservative remaining-growth budgets and never preempt. The default `reserved`
policy keeps worst-case reservations.

`--num-blocks auto --gpu-memory-utilization 0.5 --memory-reserve-mb 512` estimates
a CUDA KV pool after native model weights are created, bounded by both device
free memory and the process utilization target. Graph adds 256 MiB of reserve.
This is a headroom estimate, not a measured peak guarantee. A fixed positive
`--num-blocks` overrides automatic sizing; CPU requires a fixed size.

Set `--max-wait-seconds` for cumulative queue waiting and
`--request-timeout-seconds` for an overall timeout. `Engine.submit()` and
`submit_tokens()` also accept `deadline=time.perf_counter() + seconds` and
`max_wait_seconds=...`. Expiry is handled at scheduling boundaries. `timed_out`
and `rejected` are separate terminal statuses; one request exceeding total KV
capacity is rejected without failing other requests.

Inspect `kv_usage_ratio`, `kv_high_water_blocks`, `preemptions`,
`recomputed_tokens` and `queue_wait_seconds`. Shared pages can increase admitted
concurrency; repeated recomputation can reduce throughput. See
[PR #9 contracts and capacity benchmark](docs/development/pull_requests/0009-kv-lifecycle.md)
for configuration, recovery guarantees and measured tradeoffs.

## Native single-GPU execution

The native runtime executes planned prefill/decode batches and owns paged KV
storage, attention selection, optional prefill compilation and decode CUDA Graphs.
Transformers remains the checkpoint loader and numerical reference.

From the repository root, use a free GPU (device IDs are remapped by CUDA):

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python examples/offline/generate.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda:0 --attention flash --fast-ops --cuda-graph \
  --prompt '请用一句话解释 KV Cache。' --max-new-tokens 128
```

Add `--compile-prefill --async-decode` to enable compiled prefill and asynchronous
decode. First-use compilation and graph capture are additional startup costs.
Optimized execution requires the `optimized` extra and compatible CUDA packages.
Use `--attention sdpa` without optimization flags for the portable reference path.

Fast operators include fused Q/K normalization with RoPE and fused residual
addition with RMSNorm. With CUDA Graphs, stable Decode steps also update token,
position, length and physical slot metadata on the GPU and reuse Graph input
buffers. Membership changes, page growth and history replay rebuild the metadata.
For diagnosis or ablation, disable individual features with `--no-gpu-metadata`,
`--no-fused-norm-rope` or `--no-fused-add-norm`. These switches preserve the request
and scheduling interfaces. GPU metadata reuse requires Graphs; the two numerical
fusions require `--fast-ops`.

[PR #10 optimization decisions and measured comparison](docs/development/pull_requests/0010-gpu-execution.md)
records each retained optimization, rejected candidates, per-mode results,
individual ablations, first-use costs and correctness limits.

[PR #2 implementation and benchmark record](docs/development/pull_requests/0002-runtime-execution.md)
contains the measured configuration, limitations and raw results.

## Sampling and streaming

Pass immutable `SamplingParams` through `Engine.submit`, `submit_tokens`,
`generate` or `generate_stream`. Existing `max_new_tokens` and `temperature`
keywords remain supported; conflicting duplicate values are rejected.

```python
from contextlib import closing
from mango.engine import SamplingParams

params = SamplingParams(max_new_tokens=64, temperature=0.8, top_k=20,
                        top_p=0.9, min_p=0.05, seed=17)
with closing(engine.generate_stream("请解释 KV Cache。", sampling_params=params)) as stream:
    for chunk in stream:
        print(chunk.text, chunk.finished)
```

Temperature zero keeps the existing greedy path. Positive-temperature requests
filter temperature, top-k, min-p and top-p in that order on the device. A seed
uses a request-local device RNG; unseeded requests use the global device RNG.
`ignore_eos=True` continues until the length limit. Seeded draws skip intermediate
chunked Prefill and recovery outputs. Cross-device numerical identity is not
promised.

`StreamOutput.text` is the complete decoded text. To reconstruct deltas, replace
`tokens[chunk.token_offset:]` with `chunk.token_ids`, and replace
`text[chunk.text_offset:]` with `chunk.delta_text`. Offsets handle incomplete byte
tokens, tokenizer text rewrites and complete terminal snapshots. Closing a live
iterator cancels its request and reclaims KV.

Use `AsyncEngine.from_pretrained(args)` as an async context for concurrent
streams. `await engine.submit(...)` returns an `AsyncStream`; consume it with
`async for` and use `async with stream` to cancel on early exit. The model and
all Engine operations run on one dedicated thread. Each stream has a bounded
queue; a slow consumer cancels its own request instead of blocking other work.
Do not access its underlying Engine from other threads.

The CLI accepts `--top-k`, `--top-p`, `--min-p`, `--ignore-eos`, `--seed` and
`--stream`. Select `--stream-format text` for readable text or `jsonl` for
versioned delta events. The default `legacy-jsonl` preserves existing CLI scripts.
`--stream-interval 4` emits the first update immediately, then combines up to four
new tokens between writes and always flushes the final update:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph --async-decode \
  --stream --stream-format text --stream-interval 4 \
  --prompt '请解释 KV Cache。' --max-new-tokens 256
```

Text mode writes generated text to stdout; errors use stderr. A text pipe cannot
undo a tokenizer rewrite and reports an error rather than appending duplicate
history. Use offset-aware JSONL when arbitrary replacements must be preserved.

## Local generation service

Install the optional `serve` extra and start one server worker:

```bash
uv pip install --python /home/antl/hyx/env/mangoinfer/bin/python -e '.[serve]'
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.service \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph --async-decode --max-batch-size 4 \
  --host 127.0.0.1 --port 8003
```

`mango-serve` is also available after installation. POST `/generate` accepts
`{"prompt":"请解释 KV Cache。","stream":true,"sampling":{"max_new_tokens":32}}`.
Responses are version 2 NDJSON when streaming, otherwise an unchanged complete
JSON result. Version 2 includes `version: 2`, replacement offsets and token/text
deltas, and omits the cumulative `text` field. The response header
`X-Mango-Stream-Version: 2` makes the format explicit.

```bash
curl -N http://127.0.0.1:8003/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"请解释 KV Cache。","stream":true,"stream_options":{"format":"delta","interval":4},"sampling":{"max_new_tokens":256,"temperature":0}}'

# Render text rather than displaying raw JSON events:
PYTHONPATH=. python examples/serving/stream_client.py --interval 4
```

Omitting `stream_options` uses `delta` with interval 1. Existing consumers that
require the old cumulative `text` field can request
`"stream_options":{"format":"legacy","interval":1}` (version 1 header).
Apply `tokens[token_offset:] = token_ids` and
`text = text[:text_offset] + delta_text` in either version. Offsets count Python
Unicode code points, not UTF-8 bytes. A terminal snapshot may replace prior
content; it is not additional text to append. These options require `stream:true`.
A server already running an older source version must be restarted to load these
changes; the example client's `--legacy` works with that older server.

Both `mango` and `mango-serve` resolve launch settings in the same order. CLI options
win over `--config` TOML settings, then `MANGO_*` environment variables and built-in
defaults. TOML uses snake_case keys and supports `${NAME:-fallback}`. For example,
`MANGO_TOKEN_BUDGET=512` sets the default for `--token-budget`. Add server settings
such as `port` or `log_format` only when passing the file to `mango-serve`.

| Compatibility flag | Mango setting |
|---|---|
| `--max-model-len` | `--context-length` |
| `--max-num-seqs` | `--max-batch-size` |
| `--max-num-batched-tokens` | `--token-budget` |
| `--enable-prefix-caching` | `--prefix-backend hash` |
| `--no-enable-prefix-caching` | `--prefix-backend none` |

Use `--prefix-backend radix` to select radix caching. Giving a canonical flag and
its alias different values in the same source is an error. Value types and choices
apply to environment and TOML settings too. Unimplemented launch options such as
`--tensor-parallel-size` and `--kv-cache-dtype` produce an error before model loading.

Use the presets in [`configs/serving/`](configs/serving/) for repeatable service launches.

```bash
MANGO_PYTHON=/path/to/python \
MANGO_CONFIG=$PWD/configs/serving/default.toml \
MANGO_PID_FILE=/tmp/mango-serve.pid \
scripts/mango-serve-start

scripts/mango-serve-logs
scripts/mango-serve-stop
```

The container image exposes port 8003, mounts model weights read-only, forwards
SIGTERM, and waits for `/health` before becoming healthy. Model and GPU selection
are supplied by the caller; the repository contains no host-specific path or GPU
number:

```bash
MANGO_MODEL_DIR=/path/to/model-root \
MANGO_GPU_IDS=0 \
MANGO_MODEL=/models/Qwen3-0.6B \
docker compose -f docker/compose.yaml up --build

curl http://127.0.0.1:8003/health
```

`docker/Dockerfile.dev` reuses the runtime image and mounts the checkout for
interactive development. The image stores no model weights; `MANGO_MODEL_DIR`,
`MANGO_GPU_IDS`, and `MANGO_CACHE_DIR` control host resources. The Compose
service exposes `/cache` to Torch, Triton, Inductor, and Hugging Face caches and
uses host IPC/shared memory settings suitable for future multi-process execution. `--warmup-prompt` plus
`--warmup-tokens` performs an optional readiness warmup before the startup
notification, while warmup requests are excluded from online request counters.

GET `/health` exposes readiness. `/metrics` keeps the existing JSON Engine
metrics and adds bounded serving counters, gauges and latency histograms under
`serving`; `/metrics/prometheus` exports the same serving data in Prometheus
text format. Scraping either metrics endpoint does not start request-triggered
online-stat logs. Serving metrics include request status, prompt/output tokens,
KV/cache pressure, TTFT, TPOT and completion latency; TTFT is measured to the
first generated token before stream coalescing, while client network time is
measured separately by the online benchmark.

The reusable real-HTTP harness is documented in
[`benchmarks/throughput/README.md`](benchmarks/throughput/README.md):
`benchmarks/throughput/online.py` covers native and OpenAI-compatible complete
or streaming requests, concurrency, arrival intervals, slow consumers and early
disconnects. Disconnects cancel outstanding generation. This is a small local
API with ASGI lifecycle management; production deployment features are outside
its scope.

[PR #11 contracts, review and measured overhead](docs/development/pull_requests/0011-sampling-streaming.md)
documents filtering, seeds, text offsets, cancellation, backpressure, complete
benchmark results and limitations.

[PR #12 streaming protocol, terminal usage and real HTTP measurements](docs/development/pull_requests/0012-stream-output.md)
records compatibility, coalescing, tokenizer limits and the before/after results.
The [native client example](examples/serving/README.md) also supports older servers.

## Standard text API (stage 10.2)

The service also exposes a small text-only compatibility subset:

```bash
curl http://127.0.0.1:8004/v1/models

curl http://127.0.0.1:8004/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"请解释 KV Cache。"}],"thinking":false,"max_tokens":64,"temperature":0}'

curl -N http://127.0.0.1:8004/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"请解释 KV Cache。"}],"thinking":false,"stream":true,"max_tokens":64,"temperature":0}'
```

`/v1/chat/completions` applies the model chat template to `messages`; use
`thinking:false` for Qwen3 requests when only the final answer is wanted. The
standard completion endpoint `/v1/completions` encodes its raw `prompt` directly
and does not apply a chat template. Both endpoints support `temperature`, `top_p`,
`top_k`, `seed`, `stop`, `stop_token_ids`, `max_tokens`, `stream` and `usage`.
Only text messages and `n=1` are supported. Tools, multimodal content, logprobs,
custom response formats and suffixes return a structured 400 error. A stop string
is buffered across SSE chunks so it is not leaked to the client; a stop token ID
is removed from the visible completion before the final result.

The server model alias is the model directory name. Start a new worker to load the
current source; an existing worker on port 8003 keeps its old code until restarted.
