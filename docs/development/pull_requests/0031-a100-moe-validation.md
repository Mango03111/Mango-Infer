# PR #31 — A100 上的 Qwen3-MoE 单卡验证

关联 [Issue #29](https://github.com/Mango03111/Mango-Infer/issues/29)。基线 `820fdd8`。

## 实现与问题复现

完整的 Qwen3-30B-A3B BF16 checkpoint 在 NVIDIA A100 80GB PCIe 上通过正常 CLI 入口完成加载、Prefill、Decode 和文本生成。短请求结束后 4 个 KV 页面全部回收，PyTorch 峰值分配约 57.9 GiB。

- **设备选择。** 本次主机的 CUDA 枚举顺序与 `nvidia-smi` 数字顺序不同，首次探针误选了 24 GiB GPU 并在转移模型权重时 OOM。后续使用 A100 UUID 并核对进程内设备型号、计算能力和可用容量。
- **专家输出重复性。** 基线上相同的 32 token 请求重复运行时，FlashAttention 同步和异步路径均观测到 greedy token 变化。专家合并改用逆排列恢复 Top-k 顺序，再对每个 token 的贡献做 FP32 求和，避免 CUDA `index_add_` 对同一 token 进行顺序不固定的累加。
- **编译 Prefill。** 专家执行需要读取实际路由 ID，基线 `torch.compile(fullgraph=True)` 无法跟踪这种数据依赖。编译时通过一个带固定输出形状的 PyTorch 自定义算子调用原有专家实现，保留 eager 路径和已有权重。算子内部仍逐专家计算。
- **CUDA Graph。** 原专家执行在 A100 与 RTX 4090 都因主机同步无法捕获。后续新增 Triton 专家后端后，路由 ID 保留在 GPU 上，Decode 图和 GPU 元数据更新可以复用原有运行时机制。

## 复现

将 `GPU_UUID` 设成所选 GPU 的 UUID，`MODEL_DIR` 设为本地 Qwen3-30B-A3B BF16 checkpoint。从仓库根目录执行。FlashAttention、FlashInfer 和 Triton 须与当前 PyTorch/CUDA 环境兼容。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONPATH=. \
  python benchmarks/end_to_end/moe_checkpoint.py \
  --model "$MODEL_DIR" --reference --out /tmp/moe-a100.json
```

默认矩阵测试输入长度 32 和 272，批大小 1 和 4，批量请求分别同时与交错到达。每个请求固定生成 8 token，包含一次首次测量、一次预热和三次稳态重复。重复前缀用例固定批大小为 1，并检查缓存命中与页面回收。`pressure` 用例使用小 KV 池验证抢占、重计算和重复请求后的显存占用。

通过以下命令复现最小真实模型生成。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. python -m mango.entrypoints.cli \
  --model "$MODEL_DIR" --device cuda:0 --dtype bfloat16 --attention sdpa \
  --context-length 512 --num-blocks 4 --token-budget 16 --max-batch-size 1 \
  --max-new-tokens 2 --prompt '你好。' --json
```

## 实测环境与参考对照

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA A100 80GB PCIe，计算能力 8.0，驱动 595.99.02 |
| Python / CUDA | Python 3.12.16，PyTorch 2.13.0+cu130，CUDA 13.0 |
| 模型加载 | Transformers 5.22.1，Qwen3-30B-A3B BF16，本地 16 个 safetensors 分片 |
| GPU 依赖 | FlashAttention 2.8.3+cu130torch2.13，FlashInfer 0.7.2.post1，Triton 3.7.1 |
| 默认矩阵配置 | 512 token 上下文，256 token KV 页，16 页，256 token 调度预算 |

矩阵进程加载模型与 tokenizer 用时 45.94 秒，加载峰值和驻留均约 56.87 GiB。此轮文件已在主机页缓存中。报告内 `allocated_bytes` 由 PyTorch 记录，不含 CUDA 驱动等进程外开销。

同一组权重用于 Mango-Infer 与 Transformers 参考前向。给 18 个输入 token 做 eager Prefill，Decode 参考输入使用同一个首选 token。两处的 top-1 token 分别为 `101281` 和 `38176`，与参考一致。全词表 logits 相对 L2 误差分别为 6.28% 和 2.74%，最大绝对误差分别为 1.563 和 0.813。这是该输入上的一致性结果，其他输入与执行模式可能有数值差异。

完整 CPU 检查为 `393 passed, 75 skipped`，并通过 Python 字节码编译检查。新增测试覆盖专家执行在 `fullgraph=True` 下的 Prefill 和 MoE CUDA Graph 的启动诊断。

## 首轮执行矩阵

下表为 3 次稳态重复的端到端生成吞吐中位数，单位为 tok/s。每一列使用相同输入长度、批大小及到达模式。批量值为整个批次的合计吞吐。

| 配置 | 32 / 单请求 | 32 / 同时 4 | 32 / 交错 4 | 272 / 单请求 | 272 / 同时 4 | 272 / 交错 4 |
|---|---:|---:|---:|---:|---:|---:|
| `eager` | 5.00 | 16.12 | 6.35 | 3.62 | 5.52 | 4.57 |
| `sdpa-fast` | 5.36 | 16.98 | 6.84 | 3.96 | 6.01 | 4.84 |
| `flash` | 5.39 | 20.52 | 7.25 | 3.86 | 6.06 | 4.88 |
| `fast` | 5.93 | 22.58 | 7.77 | 4.18 | 6.32 | 4.96 |
| `no-fused-norm-rope` | 5.55 | 20.94 | 7.34 | 3.95 | 6.13 | 4.93 |
| `no-fused-add-norm` | 5.90 | 22.40 | 7.41 | 4.15 | 6.51 | 5.06 |
| `async` | 5.93 | 22.54 | 8.01 | 4.17 | 6.30 | 4.99 |
| `compile` | 5.94 | 22.63 | 7.83 | 4.20 | 6.30 | 5.21 |
| `compile-async` | 5.89 | 22.37 | 7.95 | 4.14 | 6.31 | 5.17 |
| `auto-dynamic` | 5.85 | 22.20 | 7.69 | 4.11 | 6.27 | 4.93 |

- 186 次稳态试验覆盖 62 组负载。相同配置下重复生成的 token ID 一致，配置之间仍存在输出差异。异步 Decode 与相同后端的同步模式在 6 组负载上完全一致。编译 Prefill 与对应非编译模式在 32 token 输入下完全一致，272 token 输入下出现 token 差异。性能数据保留这些差异，不能据此主张各模式数值等价。
- 编译模式的首轮短请求分别耗时 66.49 秒（单请求）和 66.07 秒（同时 4 请求）。其后启用 async Decode 的试验复用了编译缓存。与相同 fast ops 路径相比，编译 Prefill 的稳态吞吐变化随负载而异。
- Hash 与 Radix 的冷请求分别执行 272 token Prefill，命中后只执行 16 token。稳态 TTFT 中位数分别为 346.9 和 342.5 ms，同负载 `fast` 无前缀缓存时为 1092.6 ms。生成吞吐分别为 6.75 和 6.83 tok/s。两种缓存均在清除后归还所有页面。
- 自动 KV 容量在实测环境分配 555 页。自动容量的生成峰值为 70.88 GiB，固定容量路径约为 58.2–58.3 GiB。
- 这轮测试中 `graph` 和 `combined` 给出 MoE CUDA Graph 配置错误。Triton 后端的补充测试另列在下文。

原始记录包含每个请求的 TTFT、TPOT、输出 token 与执行计数，以及首次和稳态分配峰值。基线复现包含原始分支的编译与捕获错误，也记录了固定顺序合并之前的 token 漂移。

- [完整矩阵](../../../benchmarks/reports/pr-0031/a100-matrix.json)
- [原始代码探针](../../../benchmarks/reports/pr-0031/baseline-smoke.json)
- [修复前重复输出](../../../benchmarks/reports/pr-0031/baseline-repeat.json)

## KV 压力与重复请求

`pressure` 使用动态策略、2 页固定 KV 池和 batch 上限 1。高优先级请求到达后抢占在途低优先级请求。两个请求均最终生成 4 个 token，记录 1 次抢占、1 次恢复、4 个重计算 token。随后执行 32 个相同请求，得到 1 种输出。PyTorch 分配前后均为 62,131,065,856 字节，两个 KV 页面全部归还，未完成请求和保留结果均为 0。此轮验证覆盖短期重复负载。结果见 [KV 压力原始数据](../../../benchmarks/reports/pr-0031/a100-pressure.json)。

A100 上的 MoE GPU 集成与参考测试共 4 项通过。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. python -m pytest -q \
  tests/integration/test_moe_gpu.py tests/correctness/test_moe_reference.py
```

## MoE Decode CUDA Graph 补充验证

原 PyTorch 专家后端在捕获期间读取 `int(expert_ids.min())`，并用 `unique`、`tolist` 和单参数 `where` 在 CPU 上决定专家循环。小规模探针在 A100 和 RTX 4090 上都复现了捕获失败，稠密模型在两张卡上都通过图重放。Triton 专家后端按输入形状确定投影网格，在设备端读取当前路由 ID 和原有权重，捕获时无须读取专家数据到主机。结果保持原有 Top-k 顺序，并以 FP32 加权归约。

单卡 Qwen3-MoE 在 `--attention flash --cuda-graph` 下自动选择 Triton。它目前覆盖 1 到 4 个 Decode token 的批次。较大批次由 PyTorch eager 执行，运行时将其计入 `graph_eager_fallbacks`。指定 `--moe-decode-backend triton` 可以在关闭 Graph 时选择同一专家后端。SM 8.0 及以上的 NVIDIA CUDA 设备支持 FP16 和 BF16 专家张量。完整 checkpoint 的数据采用 BF16。

编译 Prefill 的问题可以独立复现。本地 272 token 输入在 Inductor 下于第 2 层开始写入不同的 KV。用真实权重运行两层并保持其余执行一致时，默认编译使该层 28 个 K 与 61 个 V 元素不同。仅固定路由的计算顺序时，差异缩小到 1 个 K 和 2 个 V 元素。把路由及专家加权归约都放在保持原 PyTorch 计算顺序的编译边界内后，两层这个用例的 K、V 逐元素一致。常规 Decode 继续使用已选的专家后端。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONPATH=. \
  python benchmarks/end_to_end/moe_checkpoint.py --model "$MODEL_DIR" \
  --modes fast triton graph graph-async combined compile graph-no-gpu-metadata auto-graph pressure-graph \
  --out /tmp/moe-a100-graph.json
```

补充矩阵覆盖 48 组负载及 144 次稳态测量，各模式内的重复生成一致。下表是端到端生成吞吐中位数，4 请求列为合计吞吐。每个请求固定生成 8 个 token。

| 配置 | 32 token 单请求 | 32 token 同时 4 | 32 token 交错 4 | 272 token 单请求 | 272 token 同时 4 | 272 token 交错 4 |
|---|---:|---:|---:|---:|---:|---:|
| `fast` | 5.83 | 22.40 | 7.80 | 4.19 | 6.33 | 4.99 |
| `triton` | 8.96 | 34.85 | 11.35 | 5.45 | 7.89 | 6.25 |
| `graph` | 13.41 | 51.92 | 14.14 | 6.89 | 8.85 | 7.00 |
| `graph-async` | 13.44 | 51.64 | 14.21 | 6.89 | 8.82 | 6.97 |
| `combined` | 13.36 | 51.03 | 13.98 | 6.92 | 8.82 | 6.94 |
| `compile` | 5.89 | 22.42 | 7.72 | 4.17 | 6.26 | 4.95 |
| `graph-no-gpu-metadata` | 13.23 | 51.35 | 14.00 | 6.83 | 8.81 | 6.96 |
| `auto-graph` | 13.31 | 51.36 | 14.08 | 6.86 | 8.80 | 6.92 |

- **图重放。** `triton` 与 `graph` 在 6 组负载的 token ID 一致。短请求中位 TPOT 从 52.00 ms 降到 9.71 ms，TTFT 约 0.53 秒。首次捕获、预热及重放合计约 178–245 ms。`graph-async` 与 `graph` 的 token 一致，单卡稳态吞吐接近。
- **编译 Prefill。** `compile` 与 `fast` 的生成输出在 6 组负载一致，`combined` 与 `graph-async` 也一致。组合模式的首次短请求耗时 50.74 秒，后测的 `compile` 复用缓存。当前数据只显示编译路径的正确性恢复，同配置稳态吞吐接近。
- **专家后端与元数据。** 原 PyTorch 专家和 Triton 专家的 32 token 用例输出一致，272 token 用例仍出现 greedy token 差异。关闭 GPU 元数据更新后，6 组用例输出一致，32 token 单请求中位吞吐从 13.41 变为 13.23 tok/s。
- **显存和压力。** 固定 16 页时，Triton eager 和 Graph 生成峰值分别为 58.25 和 58.29 GiB。自动容量分配 544 页，峰值 70.66 GiB。两页压力用例触发 1 次抢占、1 次恢复、5 个重计算 token 和 7 次图重放。随后 32 次相同请求均返回相同的 token，显存分配保持为 62,139,893,760 字节，两页全部归还。

以 `(i * 17 + 11) % 32000` 构造 32 和 272 token 的输入，固定生成历史为 `[198, 197, 198, 11]`，比较 Prefill 末尾和随后三次 Decode 的 logits。开启和关闭图的 Triton 路径在 8 个位置逐元素一致。Triton 与 PyTorch 专家后端的 Decode logits 相对 L2 误差为 0.41%–1.75%。272 token 的第一个 Decode 位置中，PyTorch 的两个最高分并列，两个后端的 top-1 分别为 `197` 和 `198`。见 [固定历史数值对照](../../../benchmarks/reports/pr-0031/a100-graph-logits.json)。

[补充矩阵原始数据](../../../benchmarks/reports/pr-0031/a100-graph-matrix.json) 保留每次试验的 token、冷启动耗时、各阶段计数和分配峰值。该矩阵启动后，新增配置字段移到了数据类末尾以保留原位置参数的顺序。后续集成和 HTTP 测试采用最终配置定义。

可将集成测试指向真实 checkpoint。保留未设置 `MANGO_MOE_TEST_MODEL` 的运行以验证小模型及跨架构结果。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" MANGO_GPU_TESTS=1 MANGO_MOE_TEST_MODEL="$MODEL_DIR" \
  PYTHONPATH=. python -m pytest -q tests/integration/test_moe_gpu.py \
  tests/correctness/test_moe_reference.py
```

最终代码的 CPU 检查为 394 项通过、79 项跳过。A100 的 MoE 集成和参考测试 8 项通过，其中真实 checkpoint 覆盖批次变化、KV 翻页、取消和大批次回退。RTX 4090 的 MoE 和 CUDA Graph 冒烟测试 9 项通过，稠密模型与融合执行的回归测试 21 项通过。稠密模型的两个请求 ID 复用用例在原分支已能复现短输入的跨后端 token 差异。复用测试现在以采用相同算子的全新运行时为对照，继续检查旧请求状态是否污染新请求。

## HTTP 服务验证

使用同一 BF16 checkpoint 通过 `mango.entrypoints.service` 启动真实 HTTP 服务。两次并发 `/generate` 请求分别使用 JSON 和 NDJSON，返回相同的 8 个 token ID，各有一个结束事件。`/v1/chat/completions` 对「用一句话介绍太阳系」返回 16 个生成 token。`/metrics` 共记录 3 次请求完成、0 次失败、0 个未完成请求和 8 个空闲 KV 页。见 [HTTP 原始数据](../../../benchmarks/reports/pr-0031/a100-http.json)。

```bash
PORT=18003
CUDA_VISIBLE_DEVICES="$GPU_UUID" PYTHONPATH=. python -m mango.entrypoints.service \
  --model "$MODEL_DIR" --host 127.0.0.1 --port "$PORT" --device cuda:0 \
  --dtype bfloat16 --attention sdpa --context-length 512 --num-blocks 8 \
  --max-batch-size 2 --token-budget 256
```

服务就绪后，在另一个终端发送两个并发请求并比较 `token_ids`。

```bash
PORT=18003
for stream in false true; do
  curl -fsSN "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"你好。\",\"stream\":$stream,\"sampling\":{\"max_new_tokens\":8,\"temperature\":0,\"ignore_eos\":true}}" \
    > "/tmp/moe-generate-$stream.jsonl" &
done
wait
curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-30B-A3B","messages":[{"role":"user","content":"用一句话介绍太阳系。"}],"thinking":false,"temperature":0,"max_tokens":16}'
curl -fsS "http://127.0.0.1:$PORT/metrics"
```

补充测试使用同一 HTTP 用例，在启动命令中将 `--attention sdpa` 换成 `--attention flash --fast-ops --cuda-graph --async-decode`。流式与非流式并发请求返回相同的 8 个 token。Chat Completions 返回 16 个生成 token。三次请求结束后，服务报告 2 次图捕获、23 次重放、19 次 GPU 元数据更新、0 次失败，8 个 KV 页全部归还。见 [Graph HTTP 原始数据](../../../benchmarks/reports/pr-0031/a100-graph-http.json)。

## 长输入稳定性

同一张 A100 80GB PCIe 加载完整 Qwen3-30B-A3B BF16，使用合成 token ID 测试 1,024、4,096、8,192 token 的输入。每个长度分别测试单请求和错峰到达的双请求，每个请求 greedy 生成 16 token。四种配置使用同一 Triton Decode 后端，依次加入 CUDA Graph、异步 Decode 和编译 Prefill。关闭前缀缓存，Prefill 预算为 1,024 token，上下文上限为 8,208 token。固定分配 66 个 KV 页，可容纳两个最大长度请求。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  TORCHINDUCTOR_COMPILE_THREADS=4 PYTHONPATH=. \
  python benchmarks/end_to_end/moe_checkpoint.py --model "$MODEL_DIR" \
  --modes triton graph graph-async combined --context-length 8208 --token-budget 1024 \
  --prompt-lengths 1024 4096 8192 --batch-sizes 1 2 --scenarios staggered \
  --output-tokens 16 --warmup 0 --repeats 2 --out /tmp/moe-a100-long.json
```

每组记录首次运行和同一运行时中的两次复跑。性能统计取两次复跑的中位数，首次捕获和编译耗时单独记录。TTFT 是从请求提交到收到首 token 的时间，TPOT 是首 token 之后的平均生成间隔。错峰双请求的 TPOT 会计入另一个请求的 Prefill 占用执行时间。

| Triton Decode 配置 | 1K 单请求 TTFT / TPOT | 4K 单请求 TTFT / TPOT | 8K 单请求 TTFT / TPOT | 8K 错峰双请求 TTFT 中位数 / 最大值 |
|---|---:|---:|---:|---:|
| Eager | 0.918 s / 53.31 ms | 3.372 s / 52.74 ms | 6.669 s / 52.57 ms | 9.484 s / 12.310 s |
| CUDA Graph | 0.917 s / 10.22 ms | 3.378 s / 10.45 ms | 6.684 s / 10.58 ms | 9.458 s / 12.125 s |
| CUDA Graph + Async | 0.950 s / 10.06 ms | 3.453 s / 10.29 ms | 6.731 s / 10.43 ms | 9.359 s / 12.013 s |
| CUDA Graph + Async + Compile | 0.904 s / 10.05 ms | 3.359 s / 10.29 ms | 6.648 s / 10.42 ms | 9.260 s / 11.880 s |

72 次试验共完成 108 个请求。同一负载的输出 token ID 在四种配置和三次运行中均一致，所有试验归还全部 66 个 KV 页，未留下活动请求或结果记录。三个图模式各捕获 batch 1 和 2，各重放 321 次，未触发 eager 回退。异步模式各执行 243 次 lookahead，组合模式执行 126 次编译 Prefill 前向。8K 单请求每次执行 8 次编译 Prefill，错峰双请求每次执行 17 次。

全部试验的 PyTorch 峰值分配为 59.55–59.61 GiB。图模式完成两种批次的捕获后，4K 和 8K 测试的请求结束显存分配保持在 59.38 GiB。Eager 模式保持在 59.37 GiB。该指标来自 `torch.cuda.memory_allocated()`，只计算 PyTorch 分配给张量的显存。

8K 单请求开启 CUDA Graph 后，端到端输出吞吐由 2.15 提升至 2.34 tok/s。Decode 明显加快，但首 token 仍需约 6.7 秒，主要耗在 Prefill。编译模式的第一次 1K 单请求与双请求试验分别耗时 52.95 秒和 36.02 秒，复跑后的首 token 延迟与未编译配置接近。测试覆盖单卡、greedy 解码、最多两个并发请求、8,208 token 上下文和关闭前缀缓存的配置。

[长输入矩阵原始数据](../../../benchmarks/reports/pr-0031/a100-long-context.json)

使用 HTTP 入口复测时，输入长度以 Qwen3 聊天模板渲染后的结果为准。该 checkpoint 中，重复 8,184 次 `" cache"` 的文本经 `/generate` 渲染后为 8,192 token。复现可使用以下命令。

```bash
PORT=18031
CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=. \
  python -m mango.entrypoints.service \
  --model "$MODEL_DIR" --host 127.0.0.1 --port "$PORT" --device cuda:0 \
  --dtype bfloat16 --attention flash --fast-ops --cuda-graph --async-decode \
  --context-length 8208 --token-budget 1024 --num-blocks 66 --max-batch-size 2 \
  --max-completed-requests 2
```

```bash
PORT=18031
for stream in false true; do
  python -c 'import json, sys; print(json.dumps({"prompt": " cache" * 8184, "stream": sys.argv[1] == "true", "sampling": {"max_new_tokens": 16, "temperature": 0, "ignore_eos": True}}))' "$stream" \
    | curl -fsSN "http://127.0.0.1:$PORT/generate" -H 'Content-Type: application/json' \
      -d @- > "/tmp/moe-long-$stream.jsonl" &
done
wait
curl -fsS "http://127.0.0.1:$PORT/metrics"
```

两个并发 8K 请求分别走 JSON 和 NDJSON，另有一次相同输入的流式复跑。三个请求生成相同的 16 个 token，流式响应的偏移连续且各有一个结束事件。另一条 8K 流在收到第一个 token 后主动断开，服务记录取消并归还全部 KV 页。8,193 token 输入加 16 token 输出超出上限时，`/generate` 以 HTTP 200 返回 `status: rejected`、空 token 列表和明确的长度错误，随后 1K 请求正常完成。客户端检查这类响应时需要读取请求终态。

服务最终记录 4 次完成、1 次取消、1 次拒绝、0 次执行失败、55 次图重放和 41 次 GPU 元数据更新。66 个 KV 页全部空闲，运行时没有保留结果，调度器按配置只保留最近 2 条终态记录。见 [长输入 HTTP 原始数据](../../../benchmarks/reports/pr-0031/a100-long-http.json)。

## 2,048 token 长输出性能

在 A100 80GB PCIe 上用完整 Qwen3-30B-A3B BF16 分别测试 128 和 8,192 token 输入。输入是固定的合成 token 序列，关闭前缀缓存和 EOS 提前停止，所有请求使用 greedy 采样生成 2,048 token。每种配置测单请求和同时提交的双请求，每个用例运行两次。三种配置使用相同的 Triton Decode 专家后端和 FlashAttention，依次启用 CUDA Graph 和异步 Decode。8K 输入测两个图配置，128 token 输入另外测不启用图的 Triton 基线。上下文上限 10,240 token，Prefill 预算 1,024 token。

```bash
export CUDA_VISIBLE_DEVICES="$GPU_UUID" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=.
python benchmarks/end_to_end/moe_checkpoint.py --model "$MODEL_DIR" \
  --modes triton graph graph-async --prompt-lengths 128 \
  --context-length 10240 --token-budget 1024 --batch-sizes 1 2 --scenarios batch \
  --output-tokens 2048 --warmup 0 --repeats 1 --out /tmp/moe-short-input-long-output.json
python benchmarks/end_to_end/moe_checkpoint.py --model "$MODEL_DIR" \
  --modes graph graph-async --prompt-lengths 8192 \
  --context-length 10240 --token-budget 1024 --batch-sizes 1 2 --scenarios batch \
  --output-tokens 2048 --warmup 0 --repeats 1 --out /tmp/moe-long-input-long-output.json
```

下表使用第二次试验以避开图捕获时间，统计的是引擎层耗时。吞吐为所有请求生成的 token 数除以整轮耗时，包含 Prefill。双请求的 TTFT 取两个请求的中位数，P95 生成间隔对该轮所有请求的逐 token 间隔按最近秩计算。

| 输入 token | 并发 | 执行配置 | 总吞吐（tok/s） | TTFT（s） | 整轮耗时（s） | P95 生成间隔（ms） | 最初/最后 512 个间隔中位数（ms） |
|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 1 | Triton eager | 19.03 | 0.68 | 107.59 | 53.91 | 51.89 / 52.38 |
| 128 | 2 | Triton eager | 36.91 | 0.71 | 110.98 | 55.62 | 53.59 / 53.61 |
| 128 | 1 | CUDA Graph | 93.98 | 0.70 | 21.79 | 10.33 | 10.28 / 10.31 |
| 128 | 2 | CUDA Graph | 167.30 | 0.71 | 24.48 | 11.65 | 11.60 / 11.63 |
| 128 | 1 | CUDA Graph + Async | 95.40 | 0.70 | 21.47 | 10.17 | 10.13 / 10.16 |
| 128 | 2 | CUDA Graph + Async | 169.76 | 0.72 | 24.13 | 11.47 | 11.43 / 11.46 |
| 8,192 | 1 | CUDA Graph | 70.92 | 6.97 | 28.88 | 10.76 | 10.65 / 10.74 |
| 8,192 | 2 | CUDA Graph | 103.41 | 10.62 | 39.61 | 12.59 | 12.27 / 12.44 |
| 8,192 | 1 | CUDA Graph + Async | 72.20 | 6.83 | 28.37 | 10.58 | 10.47 / 10.57 |
| 8,192 | 2 | CUDA Graph + Async | 104.92 | 10.50 | 39.04 | 12.41 | 12.08 / 12.27 |

20 次试验完成 30 个请求，共生成 61,440 token。同一负载的 2,048 个输出 token 在复跑和所测执行配置间逐个一致。所有试验归还全部 KV 页，128 token 和 8K 输入分别使用 18 页和 80 页。未发生抢占或图回退，同一配置和负载的两次试验在结束时占用相同的 PyTorch 分配显存。峰值分别为 58.27–58.32 GiB 和 59.93–59.94 GiB。

128 token 输入的单请求使用 CUDA Graph 后，端到端吞吐提升 4.94 倍。相同图配置下，异步 Decode 的端到端吞吐再提高约 1.4%–1.8%。8K 输入的异步图单请求首 token 为 6.83 秒，前 512 个和最后 512 个生成间隔的中位数分别为 10.47 和 10.57 ms。8K 输入的两个请求同时提交时，异步图的两个 TTFT 分别为 6.90 和 14.09 秒，最大生成间隔约 945 ms。长 Prefill 与 Decode 交替执行时出现的少量停顿会拉长个别生成间隔，P95 生成间隔为 12.41 ms。

[长输出逐轮数据与输出摘要](../../../benchmarks/reports/pr-0031/a100-long-output.json)
