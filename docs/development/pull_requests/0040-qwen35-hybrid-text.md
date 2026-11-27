# PR #40 · Qwen3.5 混合架构文本推理

阶段 4.4 接入 Qwen3.5-0.8B 的单卡纯文本推理。原始 checkpoint 直接作为输入，加载器读取文本权重并恢复共享词嵌入。模型的 6 层全注意力使用 Paged KV，18 层 Gated DeltaNet 为每个活跃请求保存卷积历史和 FP32 递归矩阵。请求完成、取消或失败后归还状态槽，新请求拿到槽位时清零。BF16 配置的状态池每个槽位占约 18.63 MiB，`--max-num-seqs` 决定预留槽位数。

分块 Prefill 接着上一个分块的状态推进，不同长度的请求使用各自的边界。CUDA 上 BF16/FP16 在支持的 GPU 上使用可选的 FLA Triton 分块和 Decode 算子。FP32 以及没有 FLA 或兼容 GPU 的环境可使用 PyTorch 递归。`--fast-ops` 额外合并注意力 QKV、Gated DeltaNet 输入和 MLP gate/up 投影，并使用融合 RMSNorm 与 SwiGLU。连续槽位直接以切片读写，减少状态张量的索引复制。

本阶段支持单卡、固定 KV 预算，支持 eager、CUDA Graph Decode、编译 Prefill 和两者组合。异步 Decode、多卡切分、量化、视觉输入和 MTP 需另行适配。阶段 4.5 处理混合前缀复用、动态容量和抢占恢复。

## 启动

在已安装匹配 PyTorch 和 CUDA 的环境安装依赖。`hybrid` 安装 Qwen3.5 所需的 Transformers 和 FLA，`serve` 安装服务入口的运行依赖。

```bash
pip install -e '.[hybrid,serve]'

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX" mango-serve \
  --model "$HOME/llm_model/Qwen3.5-0.8B" --device cuda:0 \
  --host 127.0.0.1 --port 8003 --dtype bfloat16 \
  --attention sdpa --max-num-seqs 2 --max-model-len 3072 \
  --max-num-batched-tokens 128
```

运行前将 `GPU_INDEX` 设为 `nvidia-smi` 列出的空闲 GPU 编号。安装并验证 `optimized` 依赖后，可将 `--attention sdpa` 替换为 `--attention flash --fast-ops`，对应下表的 4090 优化路径。

```bash
curl -N http://127.0.0.1:8003/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-0.8B","messages":[{"role":"user","content":"请用一句话解释大模型的 KV Cache。"}],"thinking":false,"max_tokens":64,"temperature":0,"stream":true}'
```

## 正确性和生命周期

- 环境使用 PyTorch `2.13.0+cu130`、Transformers `5.22.1`、`fla-core 0.6.0` 和驱动 `595.99.02`。CPU/Gloo `make check` 共 409 项通过，82 项按环境跳过，Python 编译和变更范围 Ruff 检查通过。使用 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 对齐 CUDA 与 `nvidia-smi` 的物理编号后，RTX 4090 的 Qwen3 BF16/FP8 GPU 回归 15 项通过，A100 的 Qwen3 MoE GPU 回归 7 项通过。
- 使用原始 checkpoint 和独立的 Transformers 实现做 greedy 对照。合成输入按 `(位置 × 17 + 11) % 32000` 生成，从位置 0 开始。输入长度为 4、128、257 和 513，分别生成 16、48、32 和 16 个 token。Transformers 整段 Prefill，MangoInfer 的每步 token budget 为 128。FP32 在 RTX 4090 上 112/112 token 一致，首 token logits 的 RMSE 为 0.00096–0.00205。RTX 4090 的 BF16 对照有 109/112 token 一致，首 token logits 的 RMSE 为 0.02508–0.03424。
- BF16 唯一分叉用例的输入是固定的 128 个合成 token。两边第一个生成 token 一致。生成第二个 token 时，Transformers 的领先候选分数为 14.1250 和 14.0625，MangoInfer 将两者舍入到 14.0625。关闭融合算子后，这一步的候选分数及 token 与 Transformers 一致。BF16 的 greedy token 序列会受精度和批次形状影响。
- 在两种硬件上用真实 HTTP 服务验证聊天接口的流式拼接与非流式输出一致。以两个槽位接收四个不同长度的请求，然后断开一个原生流式请求。取消计数增加 1，两个状态槽、32 个 KV 页全部归还，Worker 无剩余请求，复用槽位后生成结果一致。RTX 4090 和 A100 的 FP32 测试中，四个请求在串行和并发下均为 128/128 token 一致。RTX 4090 BF16 的对应匹配数是 18/32、22/32、32/32 和 6/32，未达到逐 token 一致。

## Qwen3.5-0.8B 性能

RTX 4090、BF16、FlashAttention、greedy，固定生成长度。输入/批量/输出以 token 数表示。三组均使用 `benchmarks.end_to_end.execution.trial`，上下文上限 3072、48 个 KV 页、每次最多处理 128 token。短负载取三轮稳态吞吐中位数，2048 输出做了两轮并核对输出哈希。TTFT 表示首 token 延迟。并发批次的 TTFT 是每请求延迟的中位数。

| 输入 / 批量 / 输出 | 初版（tok/s） | 优化版（tok/s） | 优化版 TTFT（ms） |
|---|---:|---:|---:|
| 128 / 1 / 64 | 33.26 | 41.16 | 38.98 |
| 768 / 4 / 48 | 57.96 | 71.86 | 863.59 |
| 128 / 1 / 2048 | — | 41.75 | 40.93 |

同一 GPU 上用相同的 128 token 输入、48 token 输出和 batch 1 对照 Transformers 的独立生成循环，Transformers 为 36.08 tok/s，MangoInfer 为 40.60 tok/s。两边均按 BF16 计时。该输入存在上文所述的 greedy 分叉。MangoInfer 使用 FlashAttention 和 FLA，Transformers 使用 SDPA 和其当前安装的递归实现。

## 既有 Qwen3 性能回归

基线为合入 4.2 的 `8edf472`。在同一 A100 80GB PCIe 对 Qwen3-0.6B BF16 测试 8 组，全部逐 token 哈希一致。吞吐变化范围为 −1.02% 至 +2.16%。完整每轮数据含 TTFT、TPOT、PyTorch 张量显存和输出哈希。

| 执行模式 | 128 / 1 / 96（基线 → 本阶段，tok/s） | 1024 / 4 / 48（基线 → 本阶段，tok/s） |
|---|---:|---:|
| eager | 26.86 → 27.28 | 55.62 → 56.50 |
| CUDA Graph | 417.51 → 413.24 | 537.72 → 540.05 |
| 编译 Prefill | 51.77 → 52.51 | 144.88 → 146.76 |
| 编译、图回放、异步 Decode | 435.65 → 437.50 | 489.80 → 500.39 |

[实机测量数据](../../../benchmarks/reports/pr-0040/hybrid-text.json)

## 补充：CUDA Graph Decode 与编译 Prefill

`--cuda-graph` 捕获单步 Decode，支持实际批量 1–4。捕获及预热使用独立的临时 KV 页和状态槽。回放前将请求的槽号写入 Graph 的 GPU 缓冲区；稳定批次可以复用索引。批量超过 4 时回退到 eager，并增加 `graph_eager_fallbacks`。临时页、状态槽和 Graph 私有内存会额外占用显存，不计入请求可用页数。

`--compile-prefill` 通过 Inductor 编译分块 Prefill。变长卷积及 Gated DeltaNet 算子显式标注状态写入。批次边界与请求映射在编译外生成，避免因每轮批次里的请求不同而重新追踪算子。编译要求 CUDA、FlashAttention、BF16/FP16 和 FLA；本轮实测为 BF16。PyTorch 仍可能为大小为 1 的维度等形状编译独立版本。开启两个选项时，Prefill 由 Inductor 处理，Decode 仍由 MangoInfer 管理 Graph。

启动时可以加 `--cuda-graph`；若需要验证组合模式再加 `--compile-prefill`。建议使用已有 `optimized` 依赖的环境：

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX" mango-serve \
  --model "$HOME/llm_model/Qwen3.5-0.8B" --device cuda:0 \
  --host 127.0.0.1 --port 8003 --dtype bfloat16 \
  --attention flash --fast-ops --cuda-graph \
  --max-num-seqs 4 --max-model-len 4096 --max-num-batched-tokens 128
```

可用以下命令复跑四种模式。`fast` 是启用 FlashAttention 和融合算子的 eager 基线；`combined-sync` 保持同步 Decode。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX" \
  python -m benchmarks.end_to_end.execution \
  --model "$HOME/llm_model/Qwen3.5-0.8B" --modes fast graph compile combined-sync \
  --prompt-lengths 128 --batch-sizes 1 --output-tokens 2048 \
  --context-length 4096 --token-budget 128 --num-blocks 48 \
  --warmup 1 --repeats 3 --out /tmp/mango-qwen35-2048.json
```

实机测试使用相同 BF16 checkpoint、FlashAttention、FLA 和 `--fast-ops`。每组使用 48 个请求可用的 KV 页，上下文上限 4096，每次最多处理 128 token。短负载在首轮后计时三轮，2048 输出在首轮后计时一轮。冷态记录的是该负载在该进程的首轮，已有的磁盘编译缓存可能复用。

### 正确性与回归

实机测试输入固定的历史 token 比较每步 logits。测试覆盖批量 5 回退、非连续的槽位、首次捕获、两段 Prefill、跨 KV 页、取消和槽位复用。两张卡的 Graph 逐步 logits 与 eager 完全一致，四组 greedy 性能负载的输出哈希也一致。编译与组合模式的最大逐步 BF16 logits RMSE 分别为 RTX 4090 的 0.06238、A100 的 0.06298；候选分数接近时可能改变 greedy 输出。

A100 上对 Qwen3-0.6B BF16 的四种执行模式、两种负载做了额外 A/B，基线为开启混合模型优化之前的 4.4 实现 `3e00acf`。8 组哈希全部一致，稳态吞吐变化为 −0.90% 至 +1.40%。`make check` 共 409 项通过，83 项按环境跳过。Qwen3 的 `test_runtime_gpu.py` 在 RTX 4090 通过 11 项，Qwen3.5 的固定历史测试在两张卡上各通过 1 项。

### 稳态吞吐（生成 tok/s）

| GPU | 输入 / 并发 / 输出 | Eager | Graph | 编译 | Graph + 编译 |
|---|---|---:|---:|---:|---:|
| RTX 4090 | 128 / 1 / 64 | 41.13 | 267.73 | 40.06 | 257.66 |
| RTX 4090 | 768 / 4 / 48 | 71.89 | 157.31 | 65.86 | 138.18 |
| RTX 4090 | 3073 / 1 / 32 | 18.92 | 30.61 | 17.02 | 25.95 |
| RTX 4090 | 128 / 1 / 2048 | 41.08 | 311.20 | 40.56 | 309.87 |
| A100 80GB PCIe | 128 / 1 / 64 | 40.80 | 219.96 | 40.08 | 209.36 |
| A100 80GB PCIe | 768 / 4 / 48 | 72.07 | 152.88 | 67.13 | 131.65 |
| A100 80GB PCIe | 3073 / 1 / 32 | 18.91 | 30.43 | 17.29 | 25.91 |
| A100 80GB PCIe | 128 / 1 / 2048 | 40.96 | 247.83 | 40.34 | 246.86 |

本模型优先启用 Graph。2048 输出的 TPOT 在 RTX 4090 从 24.33 降至 3.19 ms，在 A100 从 24.41 降至 4.02 ms。对应的框架 GPU 张量峰值均增加约 125 MiB。RTX 4090 上单独计时的 batch 1 首次 Decode 图捕获、两次预热及首次回放共 80.56 ms。首次编译遇到的新形状增加首 token 延迟，128 token 的编译模式首轮 TTFT 约 30 秒；缓存和软硬件栈会影响该值。单独编译在本轮测试范围内未加速，组合模式的吞吐提升来自 Decode 图回放。

4090 上的真实 HTTP 组合模式中，非流式聊天与 SSE 拼接结果一致。断开 `/generate` 流后，2 个状态槽和 32 个请求 KV 页全部归还，原请求重新运行的输出一致。`/metrics` 记录到 298 次 Graph 回放和 27 次编译 Prefill 执行。

[四种执行模式、逐轮延迟、峰值显存和输出哈希](../../../benchmarks/reports/pr-0040/hybrid-execution.json)
