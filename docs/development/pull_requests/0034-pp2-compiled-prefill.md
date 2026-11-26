# PR #34 PP2 编译 Prefill 与 Decode CUDA Graph

对应阶段 2.2，关联 Issue [#26](https://github.com/Mango03111/Mango-Infer/issues/26)。

## 修复原理

修复前，`torch.compile(fullgraph=True)` 沿 PP forward 跟踪到通信操作。Qwen3-0.6B 在两个 rank 上均报 `P2P compilation disabled for isend/irecv`。

本阶段把单 stage 的模型计算提取为 `NativeQwen3.forward_stage`。PP Prefill 的 Inductor 图只包含该 stage 的模型计算，PP 的接收、回传与广播由外层 forward 执行。每段完成后沿用 2.1 的残差及最终 RMSNorm 语义。Decode CUDA Graph 继续捕获 Decode 使用的 PP 通信序列。Prefill 的 Inductor 内置 CUDA Graph 保持关闭，Decode 图由运行时独立管理。

编译 Prefill 和 Decode CUDA Graph 都要求 `--attention flash` 与支持 FlashAttention 的 CUDA 设备和模型精度。SDPA 搭配编译 Prefill 会在运行时配置校验阶段直接报错，FlashAttention 的 KV block 大小必须是 256 的倍数。本次验证范围为单机、同型号双卡、稠密 Qwen3 FP16、TP1/PP2/DP1。混合 TP/PP、权重和 KV 分片由后续阶段验证。

## 复现方法

2026-11-26 在两张 RTX 4090 上执行，对应本机 GPU 2 与 GPU 4。模型为 Qwen3-0.6B FP16。环境为 Python 3.12.16、PyTorch 2.13.0+cu130、CUDA 13.0、NCCL 2.29.7、驱动 595.99.02、Triton 3.7.1、FlashAttention 2.8.3 和 FlashInfer 0.7.2.post1。用固定输入 token、禁用 EOS，贪心生成 32 个 token。每个配置独立启动，预热 1 次，测量 3 次。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2
MODEL=/path/to/Qwen3-0.6B
GPU_A=0  # 可替换为 GPU UUID
GPU_B=1
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" python -m torch.distributed.run \
  --standalone --nproc-per-node=2 benchmarks/end_to_end/distributed.py \
  --model "$MODEL" --pipeline-parallel-size 2 --dtype float16 \
  --mode compile-graph --prompt-length 128 --batch-size 1 --output-tokens 32 \
  --warmup 1 --repeats 3 --out /tmp/pp2-compile-graph.json
```

`fast` 为 FlashAttention 加 fast ops，`compile` 在 `fast` 上启用编译 Prefill。`graph` 为 `fast` 加 Decode CUDA Graph，`compile-graph` 同时启用编译 Prefill 和 Decode CUDA Graph，`combined` 再启用异步 Decode。`compiled_prefills` 统计实际走编译入口的 Prefill 执行批次。`graph_captures`、`graph_replays` 和 `graph_eager_fallbacks` 分别统计捕获、回放及回退到 eager Decode 的次数。

普通 CLI 用法如下。示例为两个 worker 处理同一请求，两个 rank 都会输出结果。

```bash
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" python -m torch.distributed.run \
  --standalone --nproc-per-node=2 --module mango.entrypoints.cli \
  --model "$MODEL" --dtype float16 --pipeline-parallel-size 2 \
  --distributed-backend nccl --attention flash --fast-ops --compile-prefill --cuda-graph \
  --prompt '用一句话说明 KV Cache 的作用。' --max-new-tokens 8 --ignore-eos --json
```

## 正确性和性能

20 组 PP2 配置在预热和正式测量中全部通过。两个 rank 的生成 token 都与 PR #33 的同形状单卡参考一致。各 rank 记录到每轮 1～5 次编译 Prefill 执行。开启 Decode 图的组每轮回放 31～35 次，未发生 eager Decode 回退。单卡 `compile-graph` 冒烟也与同一参考一致。

以下是 PP2 端到端生成吞吐中位数，单位为 tok/s。每组按一次逻辑批次统计，取最慢 rank 的耗时。

| 输入 token | 批量 | fast | compile | graph | compile-graph | combined |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 93.47 | 91.89 | 371.89 | 379.00 | 427.10 |
| 128 | 4 | 352.06 | 347.27 | 1417.42 | 1418.94 | 1525.44 |
| 512 | 1 | 92.47 | 91.17 | 385.31 | 392.99 | 399.66 |
| 512 | 4 | 263.62 | 275.03 | 751.73 | 795.11 | 828.15 |

编译 Prefill 单独开启后，预热吞吐相对 `fast` 变化约 −2% 至 +4%。在 Decode 图上叠加编译 Prefill 后，四组测得约 +0.1% 至 +5.8%。主要吞吐增益出现在启用 Decode 图时。首次预热的端到端用时在有编译的 PP2 组为 15.45～27.57 秒，单开图为 2.53～2.99 秒。该用时包含首次触发编译或载入编译缓存、图捕获与生成。测试使用当时已有的本机编译缓存。

原始数据保留预热和每次测量的延迟、输出哈希及每个 rank 的运行计数。[矩阵数据](../../../benchmarks/reports/pr-0034/matrix.json)

## 回归检查

```bash
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" MANGO_DISTRIBUTED_GPU_TESTS=1 \
  MANGO_TEST_MODEL="$MODEL" python -m pytest -q tests/integration/test_pipeline_gpu.py
```

新增 GPU 回归使用批量 2，验证图模式与编译 Prefill 加图模式的输出一致，并核对每个 rank 实际走了编译 Prefill、捕获并回放 Decode 图。沿用阶段 2.1 的 FP16/BF16 残差和生命周期回归。

三项 GPU 回归均通过。使用普通 CLI 生成 8 个 token 时，两个 rank 的输出完全一致。每个 rank 执行 1 次编译 Prefill、7 次图回放，未发生回退。CPU 和 Gloo 的 `make check` 结果为 394 通过、82 跳过，改动的 Python 文件通过 Ruff 检查。
