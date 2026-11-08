# Single-GPU runtime benchmark

Run from the repository root on a free GPU:

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python benchmarks/end_to_end/runtime.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0002/runtime.json \
  --prompt-lengths 128 512 --batch-sizes 1 4 \
  --output-tokens 32 --warmup 2 --repeats 3
```

Modes are `reference`, `native-sdpa`, `native-flash`, `native-fast`,
`native-graph`, `native-compile` and `native-combined`. Use `--modes` to select a
subset. Include `reference` first to enable output-hash comparisons.

The reference uses the existing Transformers generation implementation, with a
streamer added to measure the first token. Its batched case calls the underlying
Transformers model directly; the original ModelRunner frontend accepted only
one request. This is a controlled model-level comparison, not a server benchmark.

Inputs are synthetic repeated token sequences, with the same token IDs for every
mode. EOS is disabled to guarantee equal output-token counts. Greedy output hashes
are compared; numerical differences must be reviewed separately from timings.

All reported main timings exclude initialization and warmup. Initialization and
warmup are recorded separately; warmup includes first-use compilation and capture
and can benefit from existing disk caches. Peak memory is total PyTorch allocated
memory on the selected GPU, including weights, fused projections, KV pool and graph
buffers. It excludes other processes, driver allocations and reserved allocator
memory.

TTFT measures the first batch token observed on the host. TPOT is the remaining
batch elapsed time divided by the number of decode rounds. Throughput counts all
returned output tokens divided by batch elapsed time. These are batch metrics,
not latency percentiles for a server with staggered arrivals. Raw trials and
medians are saved in JSON, together with hardware, packages, flags and source
fingerprints. The pre-squash revision records when the experiment ran; the source
fingerprint identifies the measured implementation independently of commit IDs.
