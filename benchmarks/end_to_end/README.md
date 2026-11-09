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
  --out benchmarks/reports/pr-0004/engine.json \
  --modes eager graph \
  --prompt-lengths 128 512 \
  --batch-sizes 1 4 \
  --output-tokens 32 \
  --warmup 1 --repeats 3
```

`CUDA_VISIBLE_DEVICES=2` makes physical GPU 2 appear as `cuda:0` inside the
process. The benchmark submits tokenized synthetic prompts through `Engine` so
that prompt length and batching are controlled. The `single` scenario uses batch
size 1; larger batches exercise continuous request admission and batching.

Each record contains initialization time, median end-to-end latency, throughput,
control-step count, prefill/decode token counts and an output-token SHA-256 hash.
Warmup runs are excluded from the reported medians. Use the same model, device,
software environment and flags when comparing records.

Modes:

- `eager`: SDPA execution;
- `flash`: paged FlashAttention;
- `fast`: FlashAttention plus optional fast operators;
- `graph`: FlashAttention with decode CUDA Graphs;
- `compile`: compiled prefill;
- `combined`: compiled prefill, CUDA Graphs and asynchronous decode.

The graph and combined modes require compatible CUDA dependencies and a
FlashAttention-compatible block size. The benchmark is a local single-device
measurement; it is not a network-serving latency percentile benchmark.
