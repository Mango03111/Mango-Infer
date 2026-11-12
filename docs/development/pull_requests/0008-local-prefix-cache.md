# PR #8 — Local prefix cache backends

- PR：https://github.com/Mango03111/Mango-Infer/pull/8
- 分支：`feature/local-prefix-cache`；目标：`master`。
- 基线：`01c387f6ee096c5e8d63a5d52cbf09199d3a6527`，阶段 6。
- 交付：阶段分支只保留一个最终功能 commit，以一个 commit 合入主分支；最终提交通过 PR #8 索引。

## 目标和结果

阶段 6 的 Scheduler 可以独立生成计划，但每个请求仍从零执行 Prefill，终态即释放所有 KV 页面。阶段 7 为同一 Engine/Runtime 增加完整 block 的跨请求前缀复用。相同前缀再次出现时，准入计划直接引用已计算 KV 页面，并跳过对应的 Prefill 计算。

`none` 保留默认无缓存行为；`hash` 使用链式哈希索引；`radix` 使用按完整 block 划分边的 token radix tree。两种缓存后端都只返回连续完整页面，不对部分 block 进行共享，也不复制 KV 张量。

## 接口与数据流

```text
EngineArgs / CLI：prefix_backend = none | hash | radix
  → Runtime 提供只读 snapshot，等待请求带可复用页面及分配版本
  → Scheduler 生成 Admission(cached_tokens, prefix_blocks)
  → Runtime 校验计划，先获取所有准入前缀引用，再分配本轮新页面
  → Prefill 从 cached_tokens 位置开始
  → 成功 Prefill 后发布已计算完整 prompt 页面
  → 请求完成/取消/失败时释放请求引用
  → 无引用的完整页面保留为冷缓存，容量不足时淘汰
```

| 组件 | 变化 |
|---|---|
| `PrefixCache` | none/hash/radix 选择、最长完整前缀匹配、发布、访问记录、淘汰、索引失效与清空 |
| 索引节点 | block ID、分配版本、完整 token 序列、逻辑 token 区间、链式 SHA-256、父子关系与访问序号 |
| `KVBlock` / `KVManager` | 引用计数、共享获取、冷缓存状态、活跃与可回收页面区分 |
| `PagedKVCache` | 前缀页面绑定、按需淘汰、共享页面读取、阻止公共 write API 覆盖不可变缓存页面 |
| `SchedulingSnapshot` | 等待请求的候选前缀和可回收页面 ID；lookup 不修改引用或指标 |
| `Admission` | 本轮实际绑定的 cached token 数与 `(block_id, allocation_version)` 引用 |
| 计划校验 | 前缀引用与 snapshot 一致，完整 block 边界、整数元数据、物理容量及新固定页面预算检查 |
| `Engine.clear_prefix_cache()` | 主动使索引失效；保留活跃请求引用的物理页面，空闲页面可立即回收 |
| Worker / Scheduler | 记录实际准入产生的命中指标，不把重复 snapshot/计划生成算作命中 |

### 首个输出 token 与边界

KV 本身不能直接重建 prompt 最后位置的 logits。因此始终至少重算最后一个 prompt token，最大可复用量为：

```text
floor((prompt_length - 1) / block_size) × block_size
```

例如 block 为 256 tokens 时：

| Prompt 长度 | 最大命中 token | 仍需计算 token |
|---:|---:|---:|
| 128 | 0 | 128 |
| 256 | 0 | 256 |
| 257 | 256 | 1 |
| 512 | 256 | 256 |
| 513 | 512 | 1 |
| 1024 | 768 | 256 |

完整的最后一页仍可发布，供更长 prompt 复用。只有已完成计算的完整 prompt 页面会进入索引；未计算的页面、尾部不完整页面和 Decode 新生成页面不会发布。

### Hash 与 Radix

Hash 后端使用父节点的 digest 和当前 block tokens 计算链式 SHA-256，通过 digest bucket 查找，并同时校验父节点身份与完整 tokens。即使人为让所有 digest 碰撞，不同 token 和不同父上下文也不会错误复用 KV。

Radix 后端按完整 token block 作为边遍历前缀树。每个 block 边对应一个可共享物理页；分叉在完整 block 边界保留公共祖先。这是 block 对齐的 radix 结构，不宣称支持任意 token 边界的部分页面复用。两种后端共用物理引用和淘汰策略。

### 引用、回收与异步安全

- 活跃请求持有物理页引用；缓存索引保留完整页的可复用身份。
- 原始请求结束后，只要其他请求仍引用同一页，该页就不能被分配器回收。
- 引用数为零的索引页面成为冷缓存。优先淘汰未引用的冷叶子，保留较短的公共前缀。
- 需要淘汰祖先时同步使整条后代索引失效。仍被请求引用的后代页面保留到引用结束，避免后续命中被回收的祖先。
- 物理页再次分配时增加 allocation version，旧引用不能重新绑定；清空缓存也会推进 Runtime 状态版本，使旧计划失效。
- 准入先固定本计划全部前缀引用，再分配新页，避免同计划中后续请求的候选页被提前淘汰。
- 在页面总量不足以完成分配时提前报错，不先破坏已有冷缓存。
- Prefill、Decode 异常沿用失败清理；成功发布的旧前缀保持有效。取消、EOS、关闭与清空仍遵守 pending Decode 的 GPU fence。
- 默认准入仍按请求完整最坏情况预留，不因共享页面增加准入并发上限。精细容量管理、抢占和重计算保留给阶段 8。

`Snapshot.free_blocks` 现在表示可分配量，包括物理 FREE 和可淘汰的无引用缓存页；`evictable_blocks` 用于扣除本轮准入即将固定的冷页。对外 `kv_free_blocks` 仍只表示物理 FREE 数。

### 指标定义

| 指标 | 定义 |
|---|---|
| `prefix_queries` | 实际准入的请求数，包含 miss；snapshot 查询不计数 |
| `prefix_query_tokens` | 上述请求的完整 prompt token 总数 |
| `prefix_hit_tokens` | 实际绑定并跳过 Prefill 的 token 总数 |
| `saved_prefill_tokens` | 同 `prefix_hit_tokens`，明确表达节省的 Prefill 计算量 |
| `prefix_hit_ratio` | `prefix_hit_tokens / prefix_query_tokens`，分母为零时是 0 |
| `prefix_cached_blocks` | 索引中的完整页面数，含正在被活跃请求引用的页面 |
| `prefix_evictable_blocks` | 当前无引用、可以回收的缓存页数 |
| `prefix_evictions` | 容量压力淘汰并实际回收到 FREE 的页面数，主动 clear 不计入 |

请求全部结束后，启用缓存时不要求 `kv_free_blocks == num_blocks`。应满足活跃请求和预留为零，`kv_free_blocks + prefix_evictable_blocks == num_blocks`。主动清空或关闭 Engine 后，所有页面回到 FREE。KV tensor pool 仍然预分配，因此减少 Prefill 计算不等于减少 GPU 张量池占用。

## 启动方式

原有命令默认仍关闭缓存。指定后端：

```bash
cd /home/antl/hyx/Mango-Infer
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --prefix-backend hash --prompt '请解释 KV Cache。' --max-new-tokens 32 --json
```

将 `hash` 改为 `radix` 即可切换后端。每次启动新进程都会创建空缓存；短于一个 block 的 prompt 也不会产生 block 命中。重复命中测试需要同一个 Engine 持续运行：

```python
from mango.engine import Engine, EngineArgs

engine = Engine.from_pretrained(EngineArgs(
    model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0",
    prefix_backend="hash", attention_backend="flash", cuda_graph=True,
))
try:
    # 使用稳定、足够长的共同输入；实际业务通常是长 system prompt 或文档。
    prompt = "请阅读以下说明：" + "KV Cache 保存已计算的 Key 和 Value。" * 80
    for _ in range(2):
        output = engine.generate(prompt, max_new_tokens=32)
        print(output.text)
        print(engine.metrics["prefix_hit_tokens"], engine.metrics["saved_prefill_tokens"])
    engine.clear_prefix_cache()
finally:
    engine.close()
```

相同前缀在跨 Runtime、跨进程、不同模型或重新加载后不共享；本阶段没有持久化缓存。

## 审阅记录

本次由开发执行者逐项自审并运行回归测试，未使用独立审阅 agent。

| 审阅项 | 处理与验证 |
|---|---|
| 全 prompt 命中但缺 logits | 始终至少保留一个 prompt token，覆盖 1/2/3/4/5/7/8/9 等小 block 边界及真实 513-token prompt |
| 共享页面提前释放 | KVManager 引用计数与持有者交集；生产者、部分消费者取消和最终释放后分别检查数据与引用 |
| Hash 碰撞与不同父上下文 | digest bucket 再做 parent/token 精确校验；强制相同 digest 的测试包含不同父前缀、相同后缀 |
| 冷页淘汰与旧数据误命中 | generation 和索引同步失效；强制页回收后旧前缀 miss、旧引用拒绝 |
| 父节点回收、子页面活跃 | 后代索引同时失效，活跃页面保留；真实 KV 内容读取测试验证数据仍正确 |
| 候选前缀被同计划分配覆盖 | 所有准入前缀先获取引用；执行前检查新增固定冷页和新页总需求 |
| 非法准入元数据 | token 数、页面数及引用必须为整数，伪造命中与旧计划在获取引用前被拒绝 |
| 分块 Prefill 提前发布 | 只发布已计算完整 block，未完成部分不能命中；动态到达请求验证 |
| 查找污染命中指标 | lookup 只读；只有实际准入计数，重复生成十次 snapshot/plan 不累计 |
| 异步清空与终态 | pending GPU event fence 保留；cache clear、取消、EOS、close 的 GPU 测试检查共享页及 pending 状态 |
| benchmark 前后可比性 | 独立冻结基线 checkout，完全相同 benchmark 文件和参数；EOS 关闭、固定输出、同步计时、种子请求不计入测量 |

## 测试与检查

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q

CUDA_VISIBLE_DEVICES=2 MANGO_GPU_TESTS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q --disable-warnings

PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python \
  -m compileall -q mango tests benchmarks

git diff --check
```

新增 CPU 测试覆盖匹配边界、分叉、引用、哈希碰撞、淘汰、缓存清空、计划校验、异常恢复和 100 次容量压力循环。真实 Qwen3 GPU 测试覆盖 eager、flash、fast、graph、compile、combined 两后端及异步取消/EOS/关闭。原有无缓存回归、100 连续请求、计划独立性和输出正确性测试继续运行。

## 性能对比方法

模型：`/home/antl/llm_model/Qwen3-0.6B`；物理 GPU 2：RTX 4090；Python 虚拟环境：`/home/antl/hyx/env/mangoinfer`。阶段 6 基线在独立 checkout `01c387f` 测量，避免开发中的文件修改改变已加载代码对应的源码指纹。

使用确定性合成 token IDs，通过 `Engine.submit_tokens()` 进入控制和执行链路，不计 tokenizer/模板处理；正常用户文本接口仍使用 chat template。

对比三类对象：阶段 6 无缓存、阶段 7 `none`、阶段 7 `hash/radix`。每个对象采用相同 workload：

- eager / graph / combined；模式定义与端到端基准一致。
- prompt 长度 512 / 1024、batch 1 / 4、每请求 32 输出 tokens，greedy，关闭 EOS。
- `cold`：每轮先清空缓存；没有种子请求。
- `repeat`：清空后在计时外完成相同 prompt 的种子请求，再测相同输入。
- `fork`：清空后完成种子，测量时改写 prompt 最后一个完整 block，保留其余公共前缀。
- 每个 workload 预热一次、测量三次；每次试验独立重新建立 cold/seed 条件。
- 同步包围请求循环，计入提交和调度执行；初始化、预热、清空、种子、输出解码/hash 与结果释放均不计入。
- TTFT 为每请求首个可见 token 相对该次 batch 提交开始的时间；记录逐次值及中位数。
- raw JSON 保存实际 Prefill/Decode token 数、命中与计算节省、终态页面、GPU tensor 峰值分配、输出 hash 和环境信息。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/prefix.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0008/after-prefix.json \
  --backends none hash radix --modes eager graph combined \
  --prompt-lengths 512 1024 --batch-sizes 1 4 \
  --output-tokens 32 --warmup 1 --repeats 3
```

在阶段 6 checkout 运行同一个 benchmark 文件时使用 `--backends none`，输出 `before-prefix.json`；benchmark 可检测旧 EngineArgs 不包含缓存配置。该脚本只做兼容运行，不修改基线推理代码。

## 验证及性能结果

验证日期：2026-11-12。

- CPU 完整测试：**177 passed、41 skipped**。
- GPU opt-in 完整测试：**217 passed、1 skipped**；跳过项由真实 GPU 测试覆盖。
- 新增 71 个 CPU 测试实例和 18 个真实 GPU 测试实例。
- 原有无缓存模式、100 次连续请求和新缓存模式 100 次容量压力测试均通过。
- 统一 CLI 带 `--prefix-backend hash` 成功完成真实模型生成；关闭后 KV 页面全部回收。
- 新增 Python 文件和已修改文件 Ruff、compileall、`git diff --check` 通过。
- 前后共 **432 次测量**（基线 36×3，阶段 7 为 108×3），对应 workload 的输出 hash 全部一致，完成数、实际命中量、Prefill/Decode 工作量与终态资源检查全部通过。
- 软件环境：Python 3.12.16、PyTorch 2.13.0+cu130、CUDA 13.0；模型路径和源码指纹见原始 JSON。

重复前缀的每请求命中率：512-token prompt 为 **50%**（跳过 256 tokens），1024-token prompt 为 **75%**（跳过 768 tokens）。本轮分叉只改写最后一个完整 block，因此公共前缀的命中率与重复场景相同。冷请求全部为零命中。

### 重复前缀 TPS

表中为生成 tokens/s 中位数；变化列相对阶段 6。阶段 7 none 列用于分辨缓存收益和测量环境变化。

| 模式 | Prompt | Batch | 阶段 6 | 阶段 7 none | Hash | Radix | Hash 变化 | Radix 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 512 | 1 | 26.99 | 27.26 | 27.20 | 27.90 | +0.76% | +3.37% |
| eager | 512 | 4 | 57.86 | 58.88 | 62.24 | 62.93 | +7.57% | +8.76% |
| eager | 1024 | 1 | 26.21 | 27.06 | 27.15 | 27.42 | +3.57% | +4.60% |
| eager | 1024 | 4 | 52.03 | 53.11 | 62.20 | 61.76 | +19.55% | +18.71% |
| graph | 512 | 1 | 282.72 | 283.29 | 280.92 | 281.41 | -0.64% | -0.46% |
| graph | 512 | 4 | 502.77 | 503.69 | 667.19 | 672.60 | +32.70% | +33.78% |
| graph | 1024 | 1 | 221.45 | 221.50 | 273.43 | 274.52 | +23.47% | +23.96% |
| graph | 1024 | 4 | 328.88 | 327.82 | 640.71 | 641.04 | +94.82% | +94.92% |
| combined | 512 | 1 | 279.03 | 287.25 | 286.58 | 286.89 | +2.71% | +2.82% |
| combined | 512 | 4 | 481.19 | 499.96 | 673.06 | 671.05 | +39.87% | +39.46% |
| combined | 1024 | 1 | 214.11 | 224.01 | 278.93 | 280.36 | +30.27% | +30.94% |
| combined | 1024 | 4 | 306.02 | 326.55 | 640.31 | 644.04 | +109.24% | +110.46% |

### 重复前缀 TTFT

单位 ms，先对每 trial 的 batch 中位数取值，再报告三个 trial 的中位数。

| 模式 | Prompt | Batch | 阶段 6 | 阶段 7 none | Hash | Radix |
|---|---:|---:|---:|---:|---:|---:|
| eager | 512 | 1 | 37.13 | 36.55 | 37.33 | 37.70 |
| eager | 512 | 4 | 237.39 | 233.93 | 90.34 | 89.78 |
| eager | 1024 | 1 | 73.23 | 73.11 | 38.25 | 37.91 |
| eager | 1024 | 4 | 390.70 | 386.25 | 93.47 | 94.15 |
| graph | 512 | 1 | 29.07 | 29.13 | 29.73 | 29.78 |
| graph | 512 | 4 | 109.73 | 109.50 | 48.21 | 47.21 |
| graph | 1024 | 1 | 58.27 | 58.39 | 30.69 | 30.27 |
| graph | 1024 | 4 | 187.62 | 188.99 | 50.17 | 50.27 |
| combined | 512 | 1 | 32.95 | 29.59 | 30.34 | 30.21 |
| combined | 512 | 4 | 119.58 | 112.61 | 49.20 | 49.28 |
| combined | 1024 | 1 | 65.84 | 59.16 | 31.15 | 30.66 |
| combined | 1024 | 4 | 206.96 | 191.70 | 52.32 | 51.80 |

### 分叉前缀 TPS

| 模式 | Prompt | Batch | 阶段 6 | 阶段 7 none | Hash | Radix |
|---|---:|---:|---:|---:|---:|---:|
| eager | 512 | 1 | 26.96 | 27.81 | 27.79 | 27.46 |
| eager | 512 | 4 | 57.85 | 58.79 | 62.43 | 63.00 |
| eager | 1024 | 1 | 26.14 | 27.02 | 27.77 | 27.14 |
| eager | 1024 | 4 | 52.20 | 53.17 | 62.08 | 62.35 |
| graph | 512 | 1 | 282.72 | 283.10 | 279.38 | 281.98 |
| graph | 512 | 4 | 503.46 | 503.84 | 670.69 | 673.87 |
| graph | 1024 | 1 | 221.81 | 221.50 | 274.00 | 274.49 |
| graph | 1024 | 4 | 328.98 | 328.67 | 641.32 | 634.71 |
| combined | 512 | 1 | 278.99 | 287.13 | 286.40 | 286.86 |
| combined | 512 | 4 | 482.24 | 499.99 | 672.78 | 676.50 |
| combined | 1024 | 1 | 214.49 | 224.51 | 279.28 | 280.04 |
| combined | 1024 | 4 | 308.79 | 327.07 | 641.55 | 643.67 |

### 冷请求 TPS

| 模式 | Prompt | Batch | 阶段 6 | 阶段 7 none | Hash | Radix |
|---|---:|---:|---:|---:|---:|---:|
| eager | 512 | 1 | 27.30 | 27.62 | 27.25 | 27.18 |
| eager | 512 | 4 | 57.81 | 58.80 | 58.89 | 59.15 |
| eager | 1024 | 1 | 26.62 | 26.43 | 26.27 | 26.63 |
| eager | 1024 | 4 | 51.79 | 52.88 | 52.89 | 52.62 |
| graph | 512 | 1 | 281.85 | 282.60 | 280.89 | 282.45 |
| graph | 512 | 4 | 500.90 | 491.55 | 500.28 | 501.52 |
| graph | 1024 | 1 | 220.96 | 220.31 | 220.89 | 221.43 |
| graph | 1024 | 4 | 328.06 | 327.73 | 328.75 | 328.97 |
| combined | 512 | 1 | 278.23 | 286.60 | 276.55 | 287.58 |
| combined | 512 | 4 | 481.80 | 495.13 | 500.32 | 501.97 |
| combined | 1024 | 1 | 214.20 | 224.36 | 223.86 | 224.88 |
| combined | 1024 | 4 | 307.81 | 327.17 | 325.95 | 328.75 |

### 结果解读

1024-token、batch 4 的重复前缀中，Graph 从阶段 6 的 **328.88 tok/s** 到 Hash **640.71**、Radix **641.04 tok/s**，约提升 **95%**；对应 TTFT 从 **187.62 ms** 降至 **50.17 / 50.27 ms**，约下降 **73%**。实际 Prefill 工作量从 batch 共 4096 tokens 降为 1024，节省 3072 tokens，即 **75%**。

同一负载的 combined 从阶段 6 **306.02** 到 **640.31 / 644.04 tok/s**，相对阶段 6 约提升 **109% / 110%**；相对阶段 7 none 的 **326.55 tok/s**，缓存本身对应的实测增幅约 **96% / 97%**。不能把阶段 7 none 自身与基线的差异也全部归因于缓存。

512-token、batch 1 的 Graph 重复请求仍在约 281～283 tok/s，开启缓存略有慢化。该负载命中后依然需要一个 Prefill 批次，且 32-token Decode 在总时间中占主要部分，跳过一部分 prompt 不保证端到端 TPS 改善。

冷缓存没有复用收益。相对同轮 none，Hash 冷请求变化为 **−3.51%～+1.78%**，Radix 为 **−1.60%～+2.03%**。所有 none 场景相对阶段 6 的变化为约 **−1.87%～+6.71%**，反映当前测量没有完全隔离主机负载、GPU 时钟和执行环境差异。应同时看实际 Prefill 节省、TTFT 和相对同轮 none 的结果，不把所有观测变化直接视作代码带来的加速。

Hash 和 Radix 在本轮负载中命中量完全相同，TPS 接近；三次测量不足以断言某后端普遍更快。完整 TTFT、峰值分配和逐次数据均保留在 JSON。


## 原始数据与范围

原始数据位于 [`benchmarks/reports/pr-0008/`](../../../benchmarks/reports/pr-0008/)：

- `before-prefix.json`：阶段 6 的 36 组 workload，每组三次。
- `after-prefix.json`：阶段 7 三后端的 108 组 workload，每组三次。
- `comparison.json`：每组输出 hash、前后 TPS/TTFT、相对阶段 7 none 的收益、命中与终态资源校验。
- `cli-smoke.json`：带后端参数的统一 CLI 真实模型输出。

原始 JSON 保留测量当时的 Git revision 和工作区状态；阶段 7 在最终合并前测量，已核对其 `source_sha256` 与最终 `mango/` Python 源码一致，benchmark 文件指纹也与基线完全相同。可用 `compare_prefix.py` 重新校验全部结果。

性能结论只针对给定模型、GPU、输入长度和复用条件。冷请求和短 prompt 没有跳过 Prefill 的机会，新增索引可能带来开销。三个 trial 未隔离 GPU 时钟和主机负载，不能将差异完全归因于某一函数。完整数据保留慢化结果，不仅展示收益。

此阶段只复用本 Runtime 内的 prompt 完整页面，不发布 Decode 页，也没有跨进程/设备缓存。保守 KV 预留仍限制准入；共享前缀不能被直接解读为更高的准入并发。容量预算、抢占与重计算在阶段 8，GPU 元数据优化在阶段 9；MoE、多卡与最终 PD/KV 网络调度仍遵循路线图顺序。
