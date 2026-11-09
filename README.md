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

## Native single-GPU execution

The native runtime owns prefill/decode, paged KV storage, continuous batching,
attention selection, optional prefill compilation and decode CUDA Graphs.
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

[PR #2 implementation and benchmark record](docs/development/pull_requests/0002-runtime-execution.md)
contains the measured configuration, limitations and raw results.
