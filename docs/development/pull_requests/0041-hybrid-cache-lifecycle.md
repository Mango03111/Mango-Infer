# PR #41 · Qwen3.5 混合缓存生命周期

阶段 4.5 为 Qwen3.5-0.8B 单卡文本推理加入混合前缀复用、动态 KV 分配和抢占恢复，可与同步 eager、CUDA Graph Decode 和编译 Prefill 组合。启动与服务指标见[混合缓存使用指南](../../guides/hybrid-cache.md)。

## 实现和边界

- `mango/kv/hybrid_prefix.py` 将完整的注意力 KV 页序列、页代次、卷积历史和 FP32 递归矩阵绑定到同一个 token 边界。保留的是实际产生该递归状态的物理页。`hash` 和 `radix` 在混合模型上启用同一个稀疏精确索引；稠密模型继续使用原有的独立后端。命中保留最后至少一个 prompt token 以重算输出 logits。
- Prefill 在现有页对齐批次边界保存快照；若需要，会在最后一个可复用页边界额外切分一次。每项快照单独持有页引用。快照耗尽时按 LRU 释放，KV 页不足时优先逐出持有可释放页的快照；活跃请求持有的页保持有效。清空缓存撤销索引和快照，已运行的请求继续执行。
- 活跃状态槽跟随请求的分配与释放。抢占同时释放活跃 KV 和状态槽，重新入队时从命中快照恢复，或从零状态重放。重放使用原来的 token ID，未结束的 Prefill 及历史位置不消耗采样随机数。调度器只拿到 CPU 页引用、命中长度、对齐边界和并发上限。
- 请求、Graph 临时状态和快照使用互不重叠的槽位。快照池由模型状态字节数计算，最多 16 槽，目标上限 64 MiB，至少容纳一个状态。Qwen3.5-0.8B BF16 实测三槽共 58,613,760 bytes（55.90 MiB）；自动 KV 容量在快照池分配后估算。A100 在 `gpu_memory_utilization=0.04` 的限定预算测试中，关闭/开启快照分别可分配 330/308 个请求 KV 页。

## 正确性与实机结果

环境为 Python 3.12、PyTorch `2.13.0+cu130`、Transformers `5.22.1`、`fla-core 0.6.0`、驱动 `595.99.02`。`make check` 的 CPU/Gloo 验证 413 项通过，87 项按环境跳过；Python 编译和变更范围 Ruff 检查通过。CPU 小模型测试覆盖固定种子恢复、两种缓存配置、命中更长前缀、共享页、清空仍存活的请求、LRU 逐出与代次变化。RTX 4090 的混合架构与既有稠密 Runtime CUDA 测试共 16 项通过；A100 的 5 项混合模型测试和 MoE 相关回归通过。

| 用例 | 结果 |
|---|---|
| 真实模型输出与恢复 | 513 token 输入，固定后续历史，生成 16 token。各模式内部的单请求冷算、命中、保留快照的抢占恢复、清空快照后的全量重算，逐步 BF16 logits 完全一致。覆盖 eager、Graph、Graph + 编译。 |
| 批量 4 数值 | 对 1025 token 输入和 32 个固定历史 token，冷热并发形状不同。最大逐步 logits RMSE：RTX 4090 为 0.04658、A100 为 0.04470；最大绝对误差分别为 0.21875 和 0.25。四请求 greedy 的输出哈希在冷热间不同；单请求性能负载及抢占测试的哈希/序列一致。 |
| 真实 HTTP | A100 上同一个 823 token 聊天请求的第二次调用命中 768 token，SSE 拼接与非流式内容一致。断开原生流式请求使取消计数增加 1，两个活跃状态槽全部归还，活跃 KV 页归零。 |

## 性能

以下为 BF16、FlashAttention、融合算子、greedy。合成 prompt 的 token 按 `(位置 × 17 + 11) % 32000` 生成。预热 Graph、Prefill 和相关形状后，每组做三次冷暖配对；冷轮先清空快照，暖轮重发同一批请求。上下文上限 8192、64 个请求 KV 页、每步 512 token、并发上限 4。TTFT 取每请求中位数，吞吐为每轮生成 token 除以整轮耗时的中位数。RTX 4090 使用 Graph，A100 使用 Graph + 编译 Prefill；表中不包含首次编译成本。

| GPU / 模式 | 输入 / 并发 / 输出 | 复用 token / 请求 | 冷 → 暖 TTFT (ms) | 冷 → 暖吞吐 (tok/s) |
|---|---|---:|---:|---:|
| RTX 4090 / Graph | 4097 / 1 / 32 | 4096 | 330.66 → 25.77 | 73.48 → 245.11 |
| RTX 4090 / Graph | 1025 / 4 / 32 | 1024 | 288.42 → 28.54 | 241.40 → 852.54 |
| RTX 4090 / Graph | 4097 / 1 / 2048 | 4096 | 335.21 → 28.09 | 281.36 → 293.50 |
| A100 / Graph + 编译 | 4097 / 1 / 32 | 4096 | 384.98 → 26.98 | 62.63 → 209.32 |
| A100 / Graph + 编译 | 1025 / 4 / 32 | 1024 | 332.39 → 30.32 | 210.56 → 711.50 |

4090 的 2048 token 长输出在冷热路径的 TPOT 分别为 3.39 和 3.40 ms，收益主要来自减少 Prefill。未找到快照的新请求可能付出额外 Prefill 成本：A100 Graph、500 token 输入、32 token 输出、batch 1，关闭缓存的 TTFT 为 38.61 ms，开启后的冷/暖 TTFT 为 76.40/38.62 ms。4090 四请求用例关闭缓存的 TTFT 为 249.14 ms，开启冷缓存为 288.42 ms。对短 prompt 或低重复率的负载，建议保持默认 `none`。

抢占测试使用 1025 token 低优请求，生成 8 token 后提交高优请求，待其完成再计时第一个恢复输出。保留快照和清空快照两种分支的生成序列一致。

| GPU | 全量重算 → 恢复快照：重算 token | 全量重算 → 恢复快照：首个恢复输出 (ms) |
|---|---:|---:|
| RTX 4090 | 1032 → 8 | 127.06 → 50.60 |
| A100 | 1032 → 8 | 147.15 → 59.24 |

## 原有路径回归

RTX 4090 以已合入的 `f2e7096` 为基线。自动抓取完整输出哈希，Qwen3-0.6B 和 Qwen3.5-0.8B 各 6 组全部一致。基线和新版本均保持 `prefix_backend=none`、`kv_policy=reserved`。Qwen3-0.6B 稳态吞吐变化 +0.09% 至 +2.06%。Qwen3.5-0.8B eager 与 Graph 四组变化 −0.17% 至 +1.25%；组合模式短负载 −0.72%。组合模式四请求首次测得 −2.85%，两组交替复测的变化为 −0.30% 和 +0.86%，未复现持续下降。原始样本包含 TTFT/TPOT、显存峰值、运行计数和输出哈希。

## 复跑与原始数据

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX" \
  python -m benchmarks.end_to_end.hybrid_cache \
  --model "$HOME/llm_model/Qwen3.5-0.8B" --mode graph --long \
  --output /tmp/mango-hybrid-cache.json
```

加上 `--prefix-backend none` 可测关闭缓存的基线，使用 `--mode combined-sync` 可测 Graph + 编译。GPU 正确性测试设置 `MANGO_GPU_TESTS=1` 和 `MANGO_TEST_HYBRID_MODEL` 后运行 `pytest -q tests/integration/test_qwen35_hybrid_gpu.py`。

[4090 冷热与抢占](../../../benchmarks/reports/pr-0041/rtx4090-cache.json) · [4090 关闭缓存](../../../benchmarks/reports/pr-0041/rtx4090-no-cache.json) · [A100 冷热与抢占](../../../benchmarks/reports/pr-0041/a100-cache.json) · [A100 自动容量与短输入](../../../benchmarks/reports/pr-0041/a100-auto-boundary.json) · [HTTP 验证](../../../benchmarks/reports/pr-0041/a100-http.json) · [回归数据](../../../benchmarks/reports/pr-0041/regression.json)
