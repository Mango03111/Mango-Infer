# PR #27: Fine-Grained FP8 Linear Backend

## Result

This change adds single-GPU fine-grained FP8 execution for dense Qwen3 models. It supports both a checkpoint that already contains FP8 weights and online quantization of an FP16/BF16 checkpoint during load. MangoInfer replaces the upstream FP8 Linear forward with a local Triton implementation, so an offline inference host does not need to download a kernel repository at first request.

The measured benefit on RTX 4090 is weight-memory reduction and faster load. The local FP8 path is slower than BF16 in these tests, so this PR does not claim a throughput improvement. NVFP4, quantized MoE experts, and FP8 with TP/PP/DP remain out of scope for this delivered portion; Stage 13 stays in progress until those paths are implemented and validated.

## User Interface

The shared CLI and service parser accept `--quantization auto|none|fp8|nvfp4`.

- `auto` uses quantization metadata from the checkpoint; an ordinary BF16/FP16 checkpoint remains unchanged.
- `fp8` quantizes a supported dense checkpoint at load time, or loads a compatible FP8 checkpoint when it already has FP8 metadata.
- `none` loads normal weights, or dequantizes an FP8 checkpoint to the selected floating-point dtype.
- `nvfp4` fails during startup with an explicit unsupported-backend error.

Install the optional loader dependency with `pip install -e '.[quantized]'`. The optional group pins Transformers 5 or newer and includes Accelerate. The execution kernel is implemented in MangoInfer's Triton code and does not use remote kernel loading.

Example commands:

```bash
mango --model "$MODEL_FP8" --quantization auto --device cuda:0
mango --model "$MODEL_BF16" --quantization fp8 --device cuda:0
mango --model "$MODEL_FP8" --quantization none --device cuda:0
```

The service command uses the same parameter through its shared launch parser. The effective quantization mode is included in the worker startup log.

## Execution Design

`mango/quantization/` owns metadata detection, capability checks, FP8 Linear dispatch, and the blockwise Triton kernels. `ModelRunner` passes explicit online-quantization configuration to Transformers and patches loaded FP8 Linear modules to call the local backend. The native Qwen3 path keeps quantized Q/K/V and gate/up projections separate so their per-block scales remain aligned; other model projections use the same Linear adapter.

The kernel dynamically quantizes each activation row to E4M3, performs FP8 matrix multiplication in 128-element K blocks, applies the checkpoint's `[128, 128]` inverse block scales, and returns the original activation dtype. It validates the weight type, block size, scale shape, input width, and GPU capability before execution. The tested hardware must provide compute capability 8.9 or newer.

FP8 execution is currently restricted to single-GPU dense Qwen3. MoE quantization is rejected before worker startup because this implementation does not yet cover the grouped expert kernels. FP8 with any distributed size greater than one is also rejected; the distributed ownership and sharding gaps are tracked with Stage 12 issue [#26](https://github.com/Mango03111/Mango-Infer/issues/26).

## Validation

Unit and integration coverage includes launch-option parsing, checkpoint metadata validation, explicit dequantized loading, unsupported NVFP4 diagnostics, FP8 type detection, quantized Linear numerical error, pre-quantized Qwen3 end-to-end generation, and online quantization of a dense Qwen3 checkpoint.

GPU integration tests were run on GPU2 with both local Qwen3 checkpoints:

```bash
MANGO_GPU_TESTS=1 \
MANGO_TEST_FP8_MODEL="$MODEL_FP8" \
MANGO_TEST_MODEL="$MODEL_BF16" \
CUDA_VISIBLE_DEVICES=2 \
python -m pytest tests/integration/test_quantization_gpu.py -q
```

Result: `3 passed`. The synthetic Linear comparison against dequantized FP8 weights had maximum absolute error `0.058` and mean absolute error `0.013` for the tested matrix and activation shape.

The repository's default full suite passes with `393 passed, 73 skipped`. Running every opt-in GPU integration test additionally exposes five failures in existing attention, request-history, and metadata-reuse tests. I reran those same five cases against the clean base commit (`1c13d08`) and reproduced the same failures there, so they are recorded as baseline failures rather than regressions from this change.

The benchmark script `benchmarks/end_to_end/quantization.py` measures model load time, resident and generation peak memory, steady-state generation throughput, first-layer Q projection error, last-position logits error, top-1 agreement, and generated-token agreement. It runs a BF16 baseline, the pre-quantized checkpoint, and optionally online quantization from the baseline checkpoint.

## RTX 4090 Results

The eager comparison used Qwen3-0.6B and Qwen3-0.6B-FP8, a 15-token prompt, 32 generated tokens, context length 512, four KV blocks, one warmup, and three timed repeats. GPU2 was otherwise idle. The JSON output is in [`quantization-gpu2.json`](../../benchmarks/reports/pr-0027/quantization-gpu2.json).

| Path | Load time | Resident memory | Generation throughput | First Q projection relative L2 error | Last logits relative L2 error | Token agreement vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 baseline | 3.10 s | 1.90 GB | 26.91 tok/s | 0 | 0 | 32/32 |
| Pre-quantized FP8 checkpoint | 1.11 s | 0.89 GB | 19.32 tok/s | 2.04% | 7.94% | 31/32 |
| Online FP8 quantization | 1.57 s | 0.89 GB | 19.19 tok/s | 2.60% | 10.08% | 32/32 |

Both FP8 paths used about 46.8% of baseline resident memory, a reduction of roughly 53.2%. Pre-quantized FP8 throughput was 28.2% lower than BF16; online FP8 throughput was 28.7% lower. The measured last-logit maximum absolute errors were 2.56 and 3.97 respectively; top-1 logits matched in both comparisons. These results demonstrate memory reduction with measurable numerical drift, not a speedup.

The CUDA Graph + fast-ops comparison is recorded in [`quantization-gpu2-graph.json`](../../benchmarks/reports/pr-0027/quantization-gpu2-graph.json): BF16 reached 214.49 tok/s and FP8 reached 158.97 tok/s (74.1% of baseline), with 8/8 generated tokens matching. Resident memory remained 46.8% of BF16.

The warmed `torch.compile` comparison is recorded in [`quantization-gpu2-compile-warm.json`](../../benchmarks/reports/pr-0027/quantization-gpu2-compile-warm.json): BF16 reached 35.43 tok/s and FP8 reached 24.55 tok/s (69.3% of baseline), with 8/8 tokens matching. Compilation itself took about 46 seconds for BF16 and 60 seconds for FP8 on the first request in the separate cold run, recorded in [`quantization-gpu2-compile.json`](../../benchmarks/reports/pr-0027/quantization-gpu2-compile.json). Cold compile time is therefore reported separately from warmed generation throughput.

## Known Gaps

- NVFP4 is not implemented. RTX 4090 cannot validate native NVFP4 Tensor Core performance; the selection currently returns a clear startup error.
- FP8 MoE expert execution is not implemented. Dense Qwen3 FP8 does not imply Qwen3-MoE FP8 support.
- FP8 with TP/PP/DP is rejected until rank-local scales, sharding, and distributed execution are validated. Stage 12 issue #26 remains open.
- Current FP8 improves resident memory and checkpoint load time but reduces throughput on the measured Qwen3-0.6B workload. Kernel fusion and low-batch overhead need additional work before claiming a speed benefit.
- FP8 checkpoints may produce different token sequences even when their top-1 logits match on the measured prompt; callers should account for quantization-related output drift.
