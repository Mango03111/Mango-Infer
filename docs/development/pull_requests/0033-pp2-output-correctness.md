# PR #33 PP2 输出正确性与 CUDA Graph 验证

关联 Issue [#26](https://github.com/Mango03111/Mango-Infer/issues/26)，本文记录阶段 2.1 的实现和测试。

## 输出偏差与修复

PP2 在 fast ops 下跨 stage 只传输了最后一层的 MLP 输出。融合 Add + RMSNorm 保留的残差分支未被发送，下一 stage 收到的输入与单卡不同，Decode CUDA Graph 同样会捕获这条执行路径。修复前用单卡与 PP2 运行相同的 128 token、batch 1、32 个输出 token 请求，确认两个 PP rank 生成相同结果，但与单卡输出的 SHA-256 不同。

修复后，非末 stage 在发送前将 MLP 输出和残差相加。末 stage 使用与单卡相同的最终 RMSNorm，fast ops 下使用融合 Add + RMSNorm。这份归一化后的 hidden state 再返回给所有 rank，为采样提供相同的输入。跨 stage 仍发送一个 hidden state 张量。

## 环境和测试方法

2026-11-26 在两张 RTX 4090 上执行，单卡采用 GPU 2，PP2 采用 GPU 2 和 GPU 4，以 GPU UUID 固定设备。模型为本地 Qwen3-0.6B，吞吐矩阵使用 FP16。环境为 Python 3.12.16、PyTorch 2.13.0+cu130、CUDA 13.0、NCCL 2.29.7、驱动 595.99.02、Triton 3.7.1、Transformers 5.22.1、FlashAttention 2.8.3 和 FlashInfer 0.7.2.post1。

每组使用固定输入 token，关闭 EOS，贪心生成 32 个 token。进程独立启动，预热 1 次、测量 3 次。输出哈希按序覆盖该组全部请求。PP2 吞吐按一个逻辑批次的生成 token 数除以最慢 rank 的用时计算。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
MODEL=/path/to/Qwen3-0.6B
GPU_A=0  # 也可以填 GPU UUID
GPU_B=1
common=(benchmarks/end_to_end/distributed.py --model "$MODEL" --mode graph
  --dtype float16 --prompt-length 128 --batch-size 1 --output-tokens 32
  --warmup 1 --repeats 3)
CUDA_VISIBLE_DEVICES="$GPU_A" python "${common[@]}" --out /tmp/single.json
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" python -m torch.distributed.run \
  --standalone --nproc-per-node=2 "${common[@]}" --pipeline-parallel-size 2 --out /tmp/pp2.json
```

将 `--mode` 替换为 `eager`、`flash`、`fast` 或 `graph`，分别测量 SDPA、FlashAttention、fast ops 及叠加 Decode CUDA Graph 的路径。输入长度取 128 或 512，批量取 1 或 4。

## 单卡与 PP2 对照

| 执行模式 | 输入 token | 批量 | 单卡 tok/s | PP2 tok/s |
|---|---:|---:|---:|---:|
| eager | 128 | 1 | 26.78 | 26.70 |
| eager | 128 | 4 | 65.36 | 67.72 |
| eager | 512 | 1 | 27.13 | 27.46 |
| eager | 512 | 4 | 58.01 | 58.99 |
| flash | 128 | 1 | 33.90 | 58.61 |
| flash | 128 | 4 | 130.90 | 223.60 |
| flash | 512 | 1 | 33.18 | 58.43 |
| flash | 512 | 4 | 105.80 | 174.33 |
| fast | 128 | 1 | 52.98 | 91.24 |
| fast | 128 | 4 | 200.33 | 352.23 |
| fast | 512 | 1 | 52.67 | 91.61 |
| fast | 512 | 4 | 161.87 | 275.12 |
| graph | 128 | 1 | 361.85 | 390.40 |
| graph | 128 | 4 | 1286.28 | 1365.37 |
| graph | 512 | 1 | 354.89 | 387.32 |
| graph | 512 | 4 | 638.12 | 788.57 |

16 组配置都通过了输出校验，预热和三次测量均包含在内。图模式下每个 rank 每轮回放 31～35 次。其中 512 token、批量 4 受 512 token 的调度预算限制，请求分步进入 Decode，预热时各 rank 捕获四种批量的图，之后每轮回放 35 次。其余三组各捕获一种图，每轮回放 31 次。吞吐是同一配置下三次测量的中位数。

每次测量的延迟、输出哈希、图计数和每个 rank 的结果见 [原始结果](../../../benchmarks/reports/pr-0033/matrix.json)。

## 数值和请求生命周期回归

```bash
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" MANGO_DISTRIBUTED_GPU_TESTS=1 \
  MANGO_TEST_MODEL="$MODEL" python -m pytest -s -q tests/integration/test_pipeline_gpu.py
```

集成测试对 FP16 和 BF16 分别验证固定输入的 Prefill 与 Decode。测试比较单卡在同一层的残差和与 PP2 发送的张量，并检查两个 rank 的最终 hidden state、完整 logits、argmax 和生成 token。生命周期覆盖完成、解码中取消、解码异常和异常后恢复，对每个 rank 检查请求计数、历史清理和 KV 页回收。异常在各 rank 完成通信后注入，单 rank 通信中断和 NCCL 错误恢复未在本次验证中覆盖。

| 精度 | 跨 stage 张量与单卡残差和 | 最终 hidden 最大绝对误差 | Logits 最大绝对误差 | Argmax 与生成序列 |
|---|---|---:|---:|---|
| FP16 | 逐元素一致 | 0.046875 | 0.015625 | 一致 |
| BF16 | 逐元素一致 | 0 | 0 | 一致 |

两种精度下，PP2 两个 rank 的 logits 均逐元素一致。两项 GPU 回归通过。

CPU 和 Gloo 的 `make check` 结果为 394 通过、81 跳过，其中 GPU 测试默认跳过。改动的 Python 文件通过 Ruff 检查。

PP2 编译 Prefill 和通信拆分列入阶段 2.2。权重与 KV 资源的 rank-local 分片列入 2.3，在线 DP 路由列入 2.4。
