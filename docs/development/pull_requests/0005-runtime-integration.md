# PR #4 — Runtime and control-plane integration

- PR: https://github.com/Mango03111/Mango-Infer/pull/5
- Branch: `feature/runtime-integration`
- Target: `master`
- Baseline: `0f645a1`
- Status: merged into `master` via merge commit `2014fe0`; implementation and validation complete.
- Feature commits:
  - `e4ebc83 feat: integrate runtime and control plane`
  - `62f9213 feat: add unified inference CLI and benchmark`

## Problem and behavior

The repository had a working control plane and a working single-device runtime,
but users still needed to call lower-level components directly. This change makes
Engine the public execution entry point, adds a unified CLI, and measures the full
request path through the control plane.

## Implemented features

- `Engine.generate()` submits a prompt, runs the control loop and returns a
  `GenerationOutput` with decoded text, token IDs, prompt length and status.
- `Engine.submit_tokens()` supports controlled token inputs for benchmark and
  embedding callers.
- `Engine.output()` and `Engine.wait()` expose request results without requiring
  direct access to the scheduler.
- `SingleGPUWorker.decode()` connects generated token IDs to the loaded tokenizer.
- The CLI now loads a local model, applies the tokenizer chat template, runs the
  Engine path and prints either human-readable output or JSON.
- CLI flags expose device, dtype, KV capacity, batch size, attention backend,
  compilation, CUDA Graphs and asynchronous decode settings.
- The end-to-end benchmark covers single requests and continuous batches, records
  initialization time, latency, throughput, execution counters and output hashes.
- The benchmark reports per-trial counter deltas so warmup work is excluded from
  the measured execution counters.
- End-to-end GPU tests compare public Engine output against direct model reference
  generation for two continuous requests.

## Execution flow

```text
mango CLI
  → Engine
  → EngineCore
  → Scheduler
  → SingleGPUWorker
  → SingleGPURuntime
  → output text and metrics
```

## Usage

Human-readable output:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda:0 \
  --prompt '请解释 KV Cache。' \
  --max-new-tokens 32
```

Machine-readable output:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda:0 --max-new-tokens 32 --json
```

Benchmark:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/engine.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda:0 \
  --out benchmarks/reports/pr-0005/engine.json \
  --modes eager graph \
  --prompt-lengths 128 512 --batch-sizes 1 4 \
  --output-tokens 32 --warmup 1 --repeats 3
```

## Validation

- CPU suite: `42 passed, 14 skipped`.
- GPU Engine smoke tests: `2 passed` on physical GPU 2.
- Unified CLI smoke run: Qwen3-0.6B loaded successfully, chat-template prompt
  contained 15 tokens, four output tokens were generated and JSON metrics reported
  zero unfinished requests.
- End-to-end benchmark smoke run on physical GPU 2:

| Scenario | Prompt tokens | Batch | Throughput |
|---|---:|---:|---:|
| single | 16 | 1 | 26.83 tok/s |
| continuous | 16 | 2 | 43.98 tok/s |

The smoke benchmark used one warmup and one measured trial with four output tokens.
Its raw result is stored in
[`benchmarks/reports/pr-0005/engine-smoke.json`](../../../benchmarks/reports/pr-0005/engine-smoke.json).
The values are local measurements rather than production serving percentiles.

## Limits and next stage

- The public execution path remains single-device `tp=1`.
- The CLI currently serves one foreground invocation; a network protocol and
  streaming transport are outside this phase.
- Multi-device execution, remote KV movement and optical-network scheduling remain
  future extensions.
