# PR #3 — Engine control and worker execution

- PR: https://github.com/Mango03111/Mango-Infer/pull/3
- Branch: `feature/engine-control-plane`
- Target: `master`
- Baseline: `4078649` (`master` at phase start)
- Status: merged into `master` via merge commit `43a57a4`; implementation and validation complete.
- Feature commits:
  - `27ec032 feat: add engine core executor and worker`
  - `274dad2 feat: add single GPU device execution path`
  - `88bfa98 feat: add scheduler worker lifecycle and metrics`

## Problem and behavior

The single-device runtime already implemented model execution, paged KV storage and
continuous batching, but the public Engine only queued requests. This change adds
the control-plane execution loop that dispatches queued requests to a Worker,
applies execution results to request state, and exposes lifecycle and runtime
metrics without duplicating model execution code.

## Implemented features

- `EngineCore` dispatches scheduler requests to an `Executor` and drives one step
  of execution at a time.
- `Executor` and `WorkerResult` define the boundary between request control and
device execution.
- `SingleGPUWorker` adapts the native single-device runtime to EngineCore.
- Worker construction supports both `EngineArgs` model loading and an already
  loaded `ModelRunner`, which keeps tests and embedding paths deterministic.
- Worker prompt handling uses the tokenizer chat template when token IDs are not
  supplied by the caller.
- Request lifecycle transitions now cover cancellation and execution failure while
  preserving the existing scheduler validation.
- EngineCore records submitted, completed, failed, cancelled and unfinished
  request counts, together with control-step counts and runtime counters.
- `Engine.from_pretrained()` provides an Engine facade backed by the real worker;
  scheduler-only Engine construction remains compatible with existing callers.
- Closing the control plane drains the executor and marks in-flight requests as
  cancelled.

## Execution flow

```text
Engine.submit
  → EngineCore scheduler
  → SingleGPUWorker
  → SingleGPURuntime
  → Prefill / Decode
  → WorkerResult
  → Request status and output tokens
```

The Worker does not own admission policy or request status transitions. It maps
control-plane requests to runtime requests, forwards token IDs and sampling
parameters, and reports only observable execution changes. EngineCore remains the
owner of lifecycle transitions and control metrics.

## Validation

Commands run from the repository root:

```bash
PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q
PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python -m compileall -q mango tests
git diff --check
/home/antl/hyx/env/mangoinfer/bin/python -m ruff check \\
  mango/engine mango/control/request.py mango/control/scheduler.py \\
  tests/unit/test_engine_core.py tests/integration/test_engine_gpu.py
```

Results:

- CPU test suite: `38 passed, 12 skipped`;
- EngineCore unit tests cover normal completion, chat-template encoding,
  cancellation, worker failure, scheduler-only compatibility and close behavior;
- GPU smoke test: passed on physical GPU 2 using Qwen3-0.6B;
- GPU command:

```bash
CUDA_VISIBLE_DEVICES=2 MANGO_GPU_TESTS=1 PYTHONPATH=. \\
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q \\
  tests/integration/test_engine_gpu.py
```

The GPU test completed a real request through EngineCore, SingleGPUWorker and the
single-device runtime. The request reached `FINISHED`, emitted the requested two
tokens, and reported zero unfinished requests.

A direct Engine smoke run also loaded the local Qwen3-0.6B tokenizer and applied
its chat template. The prompt produced 15 input tokens, generated four tokens,
and completed with `unfinished_requests=0`; the control metrics reported one
submitted and one completed request.

## Limits and next stage

- The control plane currently targets one Worker and one device (`tp=1`).
- A serving protocol, streaming frontend and multi-device executor are outside
  this stage.
- Output text decoding and unified command-line integration belong to phase 4.
- Prefix sharing, remote KV movement and optical-network scheduling remain outside
  the current single-device scope.
