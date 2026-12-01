# Issue #28 FP8 投影优化测试指南

本指南在单张 SM89 CUDA GPU 上测试原生 稠密 Qwen3 W8A8 路径。对照包括上游 BF16、上游块 FP8、分支中的双投影合并，以及叠加实验内核后的 FP8 路径。实现范围、实测结果和待解决的数值差异见[提交报告](../../../docs/development/pull_requests/issue-0028-fp8-projections.md)。

## 测试条件

- 准备项目的 CUDA Python 环境，包括 Triton、FlashAttention、pytest 和[量化加载依赖](../../../docs/benchmarks/end-to-end.md)。
- 使用本地存放的同款 Qwen3-0.6B BF16 与细粒度 FP8 权重。FP8 检查点 采用动态激活量化和 128×128 权重分块。
- 使用 `CUDA_VISIBLE_DEVICES` 选择一张空闲的 SM89 GPU。测试脚本使用进程内设备编号 `cuda:0`。
- 本地仓库需要包含上游提交 `86eea9a689911207a1f82147e94a215dcff33b95`，以便运行原生基线。模型和结果路径按实际目录设置。

## 回归检查

在草稿分支的仓库根目录运行。先导出 `MODEL_BF16` 和 `MODEL_FP8`，分别指向本地 BF16 和 FP8 检查点 的绝对路径。

```bash
export PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="" MANGO_GPU_TESTS=0 make check PYTHON="$PYTHON_BIN"
git diff --check

MANGO_GPU_TESTS=1 \
MANGO_TEST_MODEL="$MODEL_BF16" \
MANGO_TEST_FP8_MODEL="$MODEL_FP8" \
  "$PYTHON_BIN" -m pytest tests/integration/test_quantization_gpu.py -q
```

GPU 回归检查三项行为。双投影合并的输出与分别调用 Linear 的输出一致。使用调优 tile 的 GEMM 在指定形状下与原有实现一致。融合归一化和行量化的输出与分开执行的 Triton 算子一致。下方的端到端性能测试会进一步验证实验路径能否配合 FlashAttention、CUDA Graph 重放和编译 Prefill 运行。

## 端到端对照测试

保持两个模型变量已导出，并选择要使用的 GPU。可以设置 `FP8_BENCH_OUT`，将结果保存到指定的绝对路径。原生基线从上游提交归档到独立目录运行，草稿分支用于测试双投影合并和实验路径。所有模型均从本地加载。

```bash
(
  set -euo pipefail
  : "${MODEL_BF16:?Set MODEL_BF16 to the local BF16 checkpoint}"
  : "${MODEL_FP8:?Set MODEL_FP8 to the matching local FP8 checkpoint}"
  root="$(git rev-parse --show-toplevel)"
  out="${FP8_BENCH_OUT:-$root/out/fp8-issue28}"
  script="$root/benchmarks/end_to_end/fp8_projections.py"
  fixture="$root/benchmarks/reports/issue-0028-fp8/workload.json"
  revision=86eea9a689911207a1f82147e94a215dcff33b95
  mkdir -p "$out"
  out="$(cd "$out" && pwd -P)"
  upstream="$(mktemp -d "$out/upstream-XXXXXX")"
  git -C "$root" archive "$revision" | tar -x -C "$upstream"

  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  python_bin="${PYTHON_BIN:-python}"
  cd "$upstream"
  PYTHONPATH="$upstream" "$python_bin" "$script" \
    --model "$MODEL_BF16" --quantization none --workload "$fixture" \
    --snapshots "$out/native-bf16.pt" --out "$out/native-bf16.json"
  PYTHONPATH="$upstream" "$python_bin" "$script" \
    --model "$MODEL_FP8" --workload "$fixture" \
    --snapshots "$out/native-fp8.pt" --against "$out/native-bf16.pt" \
    --out "$out/native-fp8.json"

  cd "$root"
  PYTHONPATH="$root" "$python_bin" "$script" \
    --model "$MODEL_FP8" --workload "$fixture" \
    --against "$out/native-fp8.pt" --out "$out/merged-fp8.json"
  PYTHONPATH="$root" "$python_bin" "$script" \
    --model "$MODEL_FP8" --workload "$fixture" --experimental-fp8 --compare-compile \
    --against "$out/native-fp8.pt" --out "$out/experimental.json"
  PYTHONPATH="$root" "$python_bin" "$script" \
    --model "$MODEL_FP8" --workload "$fixture" --experimental-fp8 --compare-compile --rounding \
    --out "$out/experimental-rounding.json"

  PYTHONPATH="$root" "$python_bin" "$script" \
    --model "$MODEL_FP8" --workload "$fixture" --experimental-fp8 \
    --against "$out/native-bf16.pt" --out "$out/experimental-vs-bf16.json"
)
```

测试清单固定三个 16-token 输入，每个输入对应 32 个用于数值对照的历史 token。所有运行都使用 batch 1、FlashAttention、长度为 512 token 的上下文、四个 256-token KV 块以及同步 Decode CUDA Graph。性能计时使用第一条输入。脚本核对每个请求完成 31 次 Decode Graph 重放。启用编译时，也核对每个请求执行一次编译 Prefill。

默认每种模式先预热两次，再在两轮中各计时五次。两种模式配对时，第二轮反转交错计时的先后顺序。模型加载和首次请求单独记录，预热后的数据用于汇总吞吐和首 token 延迟（TTFT）。

数值检查在原生运行时采样前采集 logits。相对 L2 使用参考 logits 的 L2 范数作分母，两路使用同一份固定 token 历史。自由生成对照按位置比较各自生成的 token。脚本输出的 JSON 还记录 Prefill 写入的逐层 KV 差异，以及 Prefill 最终隐藏状态是否逐元素一致。按需导出的张量快照保存在指定的输出目录中。

[RTX 4090 实测样本](results-4090.json)记录了提交报告引用的最近一轮分支复测数据。

[历史验收测试记录](Mango-Infer-FP8-Issue28-验收测试记录.md)汇总 2026-11-25 至 2026-11-30 的分析和测试，包括归因、逐项撤除、编译隔离及不同规模负载。文中的归档索引用于查找对应的历史原始文件。

补测以原生 BF16 Graph 为参照，原生 FP8 与实验 FP8 均保持相同的 FlashAttention 和 Decode CUDA Graph 设置。两组对照的生成一致与 logits 误差记录在结果 JSON 的 `bf16_graph_comparison` 字段中。
