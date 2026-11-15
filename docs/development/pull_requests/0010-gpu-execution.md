# PR #10 — GPU metadata and fused execution

- PR：<https://github.com/Mango03111/Mango-Infer/pull/10>
- 阶段：9；分支：`feature/gpu-metadata-fusion`；目标：`master`。
- 正式基线：阶段 8 的 `2950cad39f84650c6ffdeb3929a21cabb15ac294`，独立干净 checkout。
- 最终提交：`perf: optimize GPU execution and metadata updates`；全阶段合并为一个功能 commit。
- 状态：已完成开发、人工自审、正确性回归、正式性能对照和逐项消融；全阶段通过 PR 交付一个功能 commit。

## 1. 目标和采用标准

减少 Decode 的 CPU 元数据准备、Host/Device 传输以及归一化和位置编码的算子提交开销。每项候选必须记录：原始开销、具体变化、适用执行模式、正确性和生命周期验证、独立消融结果，以及保留或撤回的决定。只有可测量的性能贡献才进入最终执行代码。

本阶段保留三个优化开关，默认开启，但按执行模式生效。没有添加新的模型、调度策略、采样算法或通信功能。

## 2. 路线图逐项核对

| 计划点 | 基线状态 | 本阶段处理 | 决定与边界 |
|---|---|---|---|
| batch、slot mapping、block table、length、position 缓冲 | 每个执行步骤新建六个 GPU tensor；Graph 再复制到自己的 static inputs | 稳定 Decode 复用已有 buffer，Graph 路径直接更新其持有的 static inputs | 保留；成员或页表变化时重新构造，未引入全局 pinned staging 池 |
| 减少 Python list 到 GPU tensor 构造 | 每步构造 ids/positions/slots/tables/lengths/cu_query | 稳定步由单个 GPU kernel 更新，跳过六组 tensor 构造与 H2D | 保留；Prefill、历史回放和变化边界保留原构造流程 |
| 稳定 Decode 元数据移动到 GPU | 位置、长度、slot 在 CPU 重算 | GPU 更新位置、长度、slot 和 token 输入，静态 block table/cu_query 复用 | 保留；请求策略、页预算和所有权校验仍在 CPU |
| Q/K Norm + RoPE | 两次 Norm，加上两套逐元素旋转 | 一个 Triton kernel 联合处理 Q 和 K 的 Norm 与 RoPE | 保留；仅 fast-ops 路径启用 |
| residual + RMSNorm | residual add 后独立调用 Norm | 延后 residual 合并，用一个 kernel 返回 sum 与 normalized hidden | 保留；保留低精度加法舍入点 |
| QKV、gate/up 布局 | 已经在加载时按输出维连续拼接，只需各一次 Linear | 核对现有布局，不再增加权重副本、重排格式或无数据支撑的新分支 | 无新增实现；现有拼接是基线能力，不计为本阶段收益 |
| CUDA Graph batch bucket/padding | 已按精确 batch size 缓存 Graph | 评估 padding 候选，保留精确 batch Graph；复用 static metadata | 不加入 power-of-two padding；额外 dummy 计算和安全的 dummy KV 页管理尚无有效收益证据 |
| 异步 token 回传 | 独立 GPU token clone、pinned CPU buffer、Event 与 copy stream | 试验双缓冲复用；最终沿用基线的回传和 fence | 候选无稳定收益，撤回；不保留其开关、池和统计字段 |
| 统一执行输入协议 | 原有六 tensor 加 phase/max_query/max_key | 所有新路径沿用相同形状、dtype 和含义 | 保留协议；没有再造第二套 Prefill/Decode 接口 |

## 3. 优化 A：稳定 Decode 的 GPU 元数据与 Graph 输入复用

### 3.1 基线开销

`SingleGPURuntime._metadata()` 在 CPU 构建 token IDs、positions、物理 slots、block tables、lengths、cu_query，并逐一调用 `torch.tensor(..., device=...)`。Decode 每个请求每步只有一个 token，常见的连续步骤仅位置和长度递增，成员和页表不变，仍然重复此流程。CUDA Graph 的 `_decode_graph()` 又把这六个 tensor 复制到捕获时持有的 static inputs。

### 3.2 新流程

1. 首次 Decode 或变化边界仍执行原完整构造，得到合法、当前的六个 tensor。
2. 记录有序请求 ID、每个请求当前物理 block table、下一步预期的 cached_tokens，以及 tensor tuple。
3. 下一步必须满足：CUDA + FlashAttention + CUDA Graph、每请求一个 token、已完成原始输入和历史恢复、请求顺序和物理页表相同、cached_tokens 连续，以及上一轮 GPU sampled tokens 或 pending GPU IDs 可用。
4. `_advance` kernel 在 GPU 上同时写入 `ids`、`positions+1`、`lengths=positions+1`，并由 `table[position // block_size]` 计算物理 slot。`tables` 和 `cu_query` 不变。
5. Graph 第一次接收合法 metadata 时仍复制 static inputs，随后把稳定 Decode 的 metadata 引用指向这些 static inputs。之后直接更新它们，replay 前不再进行六次复制。
6. 调度、reserve 和 ownership 仍在 CPU 执行；页增长使 block table signature 改变，自动回到完整构造。没有放松 Scheduler Plan 校验和容量预算。

### 3.3 生命周期与同步

更新、采样和 Graph replay 都在同一执行流上排队，按 CUDA stream 顺序消费 tensor；没有可被 CPU 提前覆盖的 pinned H2D staging buffer。D2H 回传仍使用原 copy stream、Event 和 pending ticket。成员变化、Prefill、历史恢复，以及终态/抢占时使缓存失效；`close()` 清空引用。

GPU sampled token 仅用于它对应的有序请求组。恢复历史的强制 token 输入继续走原流程，不会被新采样 token 覆盖。已退休请求 ID 再次使用时也不能匹配旧状态。页表仍然以当前 reserve 结果为准，前缀页面共享或回收不会绕过所有权检查。

非 Graph 路径的消融没有稳定贡献，因此最终不启用该元数据快速路径；不会为普通 Flash/fast/compile 引入新 metadata kernel。

### 3.4 可观察证据

- `gpu_metadata_updates`：真正进入单 kernel 更新的执行批次数。
- `metadata_rebuilds`：完整 metadata 重建的批次数，包括 Prefill。
- `graph_metadata_direct_replays`：Graph 直接使用已经更新的 static inputs 的次数。

计数是 Runtime 累计值；benchmark 记录 trial delta。它们用于证明路径被执行，不把计数下降本身视为吞吐收益；实际贡献由关闭 `gpu_metadata` 的消融确认。

## 4. 优化 B：Q/K Norm 与 RoPE 融合

### 4.1 变化

原来 Q 和 K 各调用一次快速 RMSNorm，然后各自执行 split-half RoPE 的乘、加减与拼接。新的 `mango::norm_rope` 通过二维 grid 处理 token 和 Q/K heads，在一个 Triton launch 中完成两者。读取 packed QKV 中的 strided Q/K，不要求额外连续化；输出 Q 和 K 各为独立 tensor。

不同 Q/K head 数、各自的 epsilon 与归一化权重均独立处理。RoPE 沿用模型已有 cos/sin 表和 position IDs，未修改频率或布局语义。

### 4.2 数值与编译

归约在 FP32 中计算。Norm 输出先转回模型 dtype；RoPE 的两次乘法分别保留 FP16/BF16 舍入，再进行加减。kernel 禁止 FP fusion，以免把基线中分开的算术舍入点意外合并。

自定义算子提供 FakeTensor 实现，并在 Native 模型初始化时注册，避免首次 `torch.compile(fullgraph=True)` 在 forward 中触发算子注册。Graph、compile 和普通 fast 路径使用同一个接口。CPU 和未启用 fast-ops 的路径保留原 Norm/RoPE。

## 5. 优化 C：residual add 与 RMSNorm 融合

原执行顺序在 Attention 输出后、MLP 输出后进行 residual add，再在后续 Norm 中重新读取合并结果。新执行顺序保留 `hidden` 和 `residual`，延后合并到下一次 Norm：

```text
Embedding → input Norm → Attention
    → add + post-attention Norm → MLP
    → add + 下一层 input Norm → …
    → add + final Norm → logits
```

`mango::add_norm` 返回 normalized hidden 和 summed residual，不原地改写输入，方便 torch.compile 的 mutation/alias 分析。加法先转回模型 dtype，再进行 FP32 RMS 归约；避免把原本经过低精度舍入的 residual sum 当成未舍入的 FP32 和。

第一层 input Norm 仍单独执行；后续层 input Norm、post-attention Norm 与 final Norm 按上述流程融合。关闭开关时恢复原来的独立加法与 Norm，便于回归与消融。

## 6. 未进入最终实现的候选

### 6.1 pinned H2D metadata staging

曾试验 CPU staging 与 GPU buffer 复用，但连续异步步骤在 CPU 侧覆盖 pinned 源内存前需要额外的 in-flight 管理；简单复用不能仅凭“同一 GPU stream”证明 Host 写入安全。原型还为同步路径增加 CPU 拷贝。最终采用 GPU 更新，删除原型，不保留 staging pool 或无效分支。

### 6.2 Graph padding

精确 batch Graph 已存在于基线。padding 需要额外模型计算，还需要独立安全的 dummy KV 写入目标；简单复制最后一行会引入重复物理 slot 写入，不构成可接受的长期实现。没有足够的独立性能证据支持增加 scratch 页预算和新 padding 协议，因此不加入。早期探索数据未作为正式对照结果。

### 6.3 异步回传双缓冲

尝试按 batch 和交替槽复用 GPU token、pinned CPU buffer 与 Event。探索性对照没有形成稳定正贡献，部分形状出现回退。最终删除实现、开关和相关统计，继续使用原 ticket/fence 流程。该项不能记为已实现的性能优化，也不计入三项正式消融的收益。

### 6.4 新的投影权重布局

基线已有连续的 QKV 和 gate/up 拼接。没有新增格式可在当前单卡、小 batch 模型上证明额外收益，因此没有引入更多权重副本或重排开销。保留已有布局，不将基线能力重新计入本次贡献。

## 7. 开关与使用

| EngineArgs / RuntimeConfig | 默认值 | 生效范围 | CLI 关闭方式 |
|---|---|---|---|
| `gpu_metadata` | True | CUDA + FlashAttention + CUDA Graph，稳定 Decode | `--no-gpu-metadata` |
| `fused_norm_rope` | True | `fast_ops=True` | `--no-fused-norm-rope` |
| `fused_add_norm` | True | `fast_ops=True` | `--no-fused-add-norm` |

```bash
cd /home/antl/hyx/Mango-Infer
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph --compile-prefill --async-decode \
  --prompt '请简要解释 KV Cache。' --max-new-tokens 32 --json
```

三个开关都关闭可诊断优化路径的差异；它们不改变调度策略、容量参数或采样参数。优化默认只在相应执行条件满足时使用，不要求 CPU 安装或导入 Triton。

## 8. 正确性、边界和长期运行

- CPU 完整回归（CUDA 不可见）：246 passed、64 skipped。
- GPU 完整回归：309 passed、1 skipped；跳过项由真实 Graph 用例覆盖。
- 变更文件 Ruff、compileall 和 wheel 构建通过；wheel 包含新增融合模块。全仓 Ruff 仍有本阶段之外的既有问题，不将变更文件检查描述为全仓检查通过。
- 新增 15 个 CPU 测试实例：三个开关和 CLI 一致性、benchmark 的 provenance/计时/hash/工作量/覆盖范围/资源与异常数据校验。
- 新增 10 个 GPU 测试实例：FP16/BF16、1/4/128 token 的两类融合数值；256/512 block 的 slot 边界；同步/异步下页增长、成员变化、Graph 输入复用、退休后 ID 复用。
- 既有真实模型回归覆盖连续到达、百次请求、hash/radix 前缀共享、抢占与历史重放、取消、异常、超时和 pending 最后 token。
- FP16/BF16 的融合结果通过容差校验，不承诺任意近并列 logits 的跨后端 greedy argmax 永远一致。正式 benchmark 要求对应负载 token hash 一致，任何不一致都会使报告校验失败。
- 实际性能以 RTX 4090、Qwen3-0.6B FP16 为测量范围；BF16 仅有 kernel 数值测试，不宣称其他模型或硬件的性能。

### 8.1 百次请求与独立进程启动

在 graph 和 combined 下各执行 100 个相同请求，每个请求输出 16 tokens，历史上限 4。此检查使用 8 个 KV block、context 512，与正式性能用例的 64-block 配置分开记录；两者显存绝对值不能直接比较。每次请求后检查终态计数、Runtime/Worker 清理、pending ticket 与页归还；每 10 次采样显存。

| 模式 | 完成请求 | 保留历史 | 活跃 Runtime | 空闲/总 KV block | 10 次 allocated MiB 范围 |
|---|---:|---:|---:|---:|---:|
| graph | 100 | 4 | 0 | 8/8 | 1937.68～1937.68 |
| combined | 100 | 4 | 0 | 8/8 | 1937.68～1937.68 |

独立 CLI 进程开启 fast-ops、compile-prefill、CUDA Graph 与 async Decode，成功完成 32 输出 tokens；compiled Prefill 1 次、Graph replay 31 次、GPU metadata 更新和 direct replay 各 30 次、lookahead 30 次。验证首次模型初始化时自定义算子已注册，未依赖测试进程的导入顺序。

原始记录：[graph 长期运行](../../../benchmarks/reports/pr-0010/lifecycle-graph.json)、[combined 长期运行](../../../benchmarks/reports/pr-0010/lifecycle-combined.json)、[CLI](../../../benchmarks/reports/pr-0010/cli-smoke.json)、[全部验收](../../../benchmarks/reports/pr-0010/validation.json)。

## 9. 测量设计与复现

基线从 `2950cad` 的干净 checkout 运行同一个外部 benchmark 文件。当前实现与各消融变体使用相同脚本；记录 Python、torch、CUDA、依赖版本、源码 SHA-256、benchmark SHA-256、Git revision 和 dirty 状态。dirty after 的源码指纹必须与最终提交中的 `mango/*.py` 逐文件核对。

固定条件：物理 GPU 2 映射到 `cuda:0`；Qwen3-0.6B；FP16；64 个 256-token KV block；context 2048；token budget 1024；128/512-token 合成输入；batch 1/4；32 个输出 token；greedy，EOS 关闭。batch 4 同时覆盖一起提交与每两个控制步骤加入一个请求。

每组先记录一个 cold trial，再做一次额外 warmup，然后测量五次并取中位数。cold 指该组首次运行；同一 mode 的后续组仍复用先前创建的 Graph 和编译缓存，不等于每组重新初始化模型。warm/cold 不混合。CPU/设备资源检查、hash、结果读取与 release 在稳态计时外；提交、Engine/调度/执行、事件消费均在计时内。每个模式结束后释放模型/Graph 引用、重置编译缓存并回收，以免上一个模式的模型占用污染下一模式的显存值。

- TTFT：请求提交到观察到第一个 token 的墙钟时间。
- TPOT：每请求第一个到最后一个 token 的间隔除以 31；另存逐 token 间隔，不称作 p99。
- 延迟：请求提交到终态事件的时间。
- 吞吐：全部输出 token 数除以批次完整处理时间。
- 显存：torch peak/resident allocated tensor bytes，不是 nvidia-smi 的进程 reserved 总量。
- 首次 Graph 执行成本：未捕获 batch 的 `_decode_graph()` 同步墙钟时间，包含 warmup/capture/第一次 replay；不是纯 CUDA API capture 时间。
- cold E2E 可能包含编译或首次 kernel 初始化；磁盘 JIT 缓存不清空，不能解释为首次安装后的编译耗时。

```bash
# 在基线 checkout，运行复制到仓库外的相同脚本
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python /tmp/mango-stage9/execution.py \
  --model /home/antl/llm_model/Qwen3-0.6B --variant baseline \
  --modes eager flash fast graph compile combined --out /tmp/before-execution.json

# 在当前 checkout
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/execution.py \
  --model /home/antl/llm_model/Qwen3-0.6B --variant all \
  --modes eager flash fast graph compile combined --out /tmp/after-execution.json

python benchmarks/end_to_end/compare_execution.py \
  --before /tmp/before-execution.json --after /tmp/after-execution.json \
  --out /tmp/comparison.json
```

单项消融用相同脚本的 `--variant no_gpu_metadata`、`no_fused_norm_rope` 或 `no_fused_add_norm`。每次只关闭一项，其余两项保持开启；消融变化不能简单相加，也不等于该项单独开启时的独立收益。

## 10. 正式性能结果

全部 36 组对应输出一致；基线与当前实现各 180 次稳态测量，三项消融共 270 次，合计 **630 次正式测量**。另有 252 次首次 trial/warmup，不混入中位数。正式基线 `2950cad`，结果不使用更早版本的探索数据。

环境：NVIDIA GeForce RTX 4090，Python 3.12.16，torch 2.13.0+cu130，CUDA 13.0；依赖版本见原始 JSON。

### 10.1 吞吐：所有形状

单位 tok/s；百分比为当前中位数 / 基线中位数 − 1。

| 模式 / 输入 tokens / batch / 场景 | 基线 | 当前 | 变化 |
|---|---:|---:|---:|
| eager / 128 / 1 / single | 26.97 | 26.54 | -1.60% |
| eager / 128 / 4 / batch | 65.63 | 64.77 | -1.31% |
| eager / 128 / 4 / staggered | 57.95 | 57.14 | -1.40% |
| eager / 512 / 1 / single | 27.00 | 26.64 | -1.34% |
| eager / 512 / 4 / batch | 61.77 | 61.29 | -0.78% |
| eager / 512 / 4 / staggered | 58.22 | 57.58 | -1.10% |
| flash / 128 / 1 / single | 33.75 | 34.57 | +2.43% |
| flash / 128 / 4 / batch | 133.67 | 131.12 | -1.91% |
| flash / 128 / 4 / staggered | 103.73 | 102.94 | -0.76% |
| flash / 512 / 1 / single | 34.13 | 34.58 | +1.32% |
| flash / 512 / 4 / batch | 118.61 | 116.22 | -2.01% |
| flash / 512 / 4 / staggered | 102.54 | 102.66 | +0.12% |
| fast / 128 / 1 / single | 40.94 | 54.55 | +33.23% |
| fast / 128 / 4 / batch | 149.60 | 210.77 | +40.88% |
| fast / 128 / 4 / staggered | 119.16 | 162.97 | +36.76% |
| fast / 512 / 1 / single | 41.02 | 54.50 | +32.86% |
| fast / 512 / 4 / batch | 133.80 | 185.47 | +38.62% |
| fast / 512 / 4 / staggered | 119.18 | 163.36 | +37.07% |
| graph / 128 / 1 / single | 281.80 | 370.48 | +31.47% |
| graph / 128 / 4 / batch | 1022.93 | 1346.71 | +31.65% |
| graph / 128 / 4 / staggered | 561.42 | 740.25 | +31.85% |
| graph / 512 / 1 / single | 279.56 | 367.50 | +31.46% |
| graph / 512 / 4 / batch | 658.46 | 860.62 | +30.70% |
| graph / 512 / 4 / staggered | 551.41 | 721.04 | +30.76% |
| compile / 128 / 1 / single | 40.51 | 53.72 | +32.59% |
| compile / 128 / 4 / batch | 152.40 | 207.36 | +36.06% |
| compile / 128 / 4 / staggered | 116.99 | 159.07 | +35.97% |
| compile / 512 / 1 / single | 40.92 | 53.36 | +30.41% |
| compile / 512 / 4 / batch | 134.87 | 179.64 | +33.20% |
| compile / 512 / 4 / staggered | 117.13 | 157.31 | +34.30% |
| combined / 128 / 1 / single | 286.91 | 372.48 | +29.82% |
| combined / 128 / 4 / batch | 1042.06 | 1356.74 | +30.20% |
| combined / 128 / 4 / staggered | 564.92 | 700.49 | +24.00% |
| combined / 512 / 1 / single | 284.79 | 362.24 | +27.20% |
| combined / 512 / 4 / batch | 659.40 | 804.69 | +22.03% |
| combined / 512 / 4 / staggered | 558.39 | 664.65 | +19.03% |

### 10.2 TTFT、TPOT 和完成延迟

单位 ms；每格为基线 → 当前。先对每个 trial 内各请求取中位数，再对五次 trial 取中位数；不是 tail latency 或 p99。

| 模式 / 输入 / batch / 场景 | TTFT | TPOT | 完成延迟 |
|---|---:|---:|---:|
| eager / 128 / 1 / single | 36.83 → 37.47 | 37.09 → 37.68 | 1186.30 → 1205.58 |
| eager / 128 / 4 / batch | 58.36 → 59.47 | 61.04 → 61.85 | 1950.41 → 1976.17 |
| eager / 128 / 4 / staggered | 77.10 → 78.50 | 60.58 → 61.54 | 1942.90 → 1969.68 |
| eager / 512 / 1 / single | 36.97 → 37.45 | 37.03 → 37.54 | 1185.11 → 1201.29 |
| eager / 512 / 4 / batch | 91.12 → 92.37 | 62.01 → 62.39 | 2013.34 → 2028.94 |
| eager / 512 / 4 / staggered | 77.24 → 78.29 | 60.27 → 61.05 | 1932.41 → 1954.98 |
| flash / 128 / 1 / single | 32.46 → 32.65 | 29.53 → 28.81 | 948.16 → 925.64 |
| flash / 128 / 4 / batch | 32.88 → 33.02 | 29.83 → 30.42 | 957.48 → 976.17 |
| flash / 128 / 4 / staggered | 61.40 → 61.66 | 31.72 → 31.31 | 1043.30 → 1031.86 |
| flash / 512 / 1 / single | 32.36 → 32.76 | 29.21 → 28.79 | 937.54 → 925.34 |
| flash / 512 / 4 / batch | 66.24 → 66.23 | 31.27 → 31.87 | 1035.65 → 1054.50 |
| flash / 512 / 4 / staggered | 61.57 → 61.77 | 32.01 → 31.59 | 1042.26 → 1041.23 |
| fast / 128 / 1 / single | 28.71 → 21.85 | 24.29 → 18.22 | 781.56 → 586.63 |
| fast / 128 / 4 / batch | 29.19 → 22.28 | 26.66 → 18.87 | 855.57 → 607.27 |
| fast / 128 / 4 / staggered | 54.00 → 40.22 | 27.51 → 19.96 | 906.65 → 658.91 |
| fast / 512 / 1 / single | 29.09 → 22.05 | 24.22 → 18.23 | 780.05 → 587.09 |
| fast / 512 / 4 / batch | 59.08 → 44.90 | 27.75 → 19.92 | 919.19 → 662.47 |
| fast / 512 / 4 / staggered | 54.16 → 40.48 | 27.48 → 19.93 | 906.03 → 658.31 |
| graph / 128 / 1 / single | 28.89 → 21.69 | 2.73 → 2.09 | 113.53 → 86.35 |
| graph / 128 / 4 / batch | 29.23 → 22.06 | 3.09 → 2.35 | 125.10 → 95.02 |
| graph / 128 / 4 / staggered | 31.65 → 23.77 | 4.48 → 3.40 | 170.47 → 129.29 |
| graph / 512 / 1 / single | 29.35 → 21.96 | 2.74 → 2.10 | 114.44 → 87.05 |
| graph / 512 / 4 / batch | 47.65 → 36.49 | 4.59 → 3.51 | 190.04 → 145.20 |
| graph / 512 / 4 / staggered | 31.91 → 24.07 | 4.59 → 3.52 | 174.12 → 133.10 |
| compile / 128 / 1 / single | 30.69 → 26.06 | 24.49 → 18.37 | 789.85 → 595.68 |
| compile / 128 / 4 / batch | 31.11 → 27.39 | 26.08 → 19.01 | 839.81 → 617.24 |
| compile / 128 / 4 / staggered | 54.93 → 44.58 | 27.45 → 20.26 | 905.77 → 672.53 |
| compile / 512 / 1 / single | 30.58 → 28.33 | 24.23 → 18.42 | 782.01 → 599.68 |
| compile / 512 / 4 / batch | 60.96 → 52.61 | 27.45 → 20.38 | 912.02 → 684.58 |
| compile / 512 / 4 / staggered | 55.31 → 46.20 | 27.49 → 20.39 | 907.48 → 678.43 |
| combined / 128 / 1 / single | 30.18 → 25.68 | 2.62 → 1.94 | 111.51 → 85.89 |
| combined / 128 / 4 / batch | 31.01 → 26.79 | 2.96 → 2.18 | 122.80 → 94.32 |
| combined / 128 / 4 / staggered | 34.06 → 28.85 | 4.43 → 3.46 | 171.32 → 136.13 |
| combined / 512 / 1 / single | 30.42 → 27.61 | 2.64 → 1.96 | 112.34 → 88.32 |
| combined / 512 / 4 / batch | 49.36 → 43.55 | 4.53 → 3.61 | 189.74 → 155.50 |
| combined / 512 / 4 / staggered | 34.10 → 30.68 | 4.51 → 3.63 | 173.99 → 143.17 |

### 10.3 显存与首次执行

显存为各模式六种形状中最大的五次稳态 peak/resident 中位数，单位 MiB。首次 trial E2E 选该模式的 128-token/batch-1 组；init 是模型构建与加载时间，均为本机本次测量，包含文件系统和磁盘 JIT 缓存影响。

| 模式 | peak MiB 基线 → 当前 | resident MiB 基线 → 当前 | init s 基线 → 当前 | 首组 cold E2E ms 基线 → 当前 |
|---|---:|---:|---:|---:|
| eager | 3551.04 → 3551.07 | 3498.01 → 3498.01 | 3.93 → 3.93 | 1571.67 → 1580.57 |
| flash | 3550.31 → 3550.29 | 3498.01 → 3498.01 | 2.00 → 1.95 | 956.64 → 943.21 |
| fast | 3550.31 → 3550.04 | 3498.01 → 3498.01 | 3.15 → 3.05 | 1280.51 → 1318.90 |
| graph | 3585.72 → 3585.46 | 3533.43 → 3533.43 | 1.84 → 1.61 | 198.84 → 148.67 |
| compile | 3518.10 → 3518.10 | 3498.01 → 3498.01 | 1.89 → 1.69 | 13870.44 → 10150.81 |
| combined | 3553.52 → 3553.52 | 3533.43 → 3533.43 | 1.88 → 1.82 | 12578.89 → 9361.63 |

首次 Graph 执行包含两次 warm forward、capture 和首次 replay。每种 batch 只在首次遇到时记录；后续同形状复用已有 Graph。

| 模式 / 捕获 batch | 基线 ms | 当前 ms |
|---|---:|---:|
| graph / 1 | 76.61 | 57.44 |
| graph / 2 | 81.75 | 85.14 |
| graph / 3 | 102.50 | 66.64 |
| graph / 4 | 129.16 | 58.45 |
| combined / 1 | 76.22 | 66.66 |
| combined / 2 | 83.42 | 80.94 |
| combined / 3 | 84.20 | 57.89 |
| combined / 4 | 85.23 | 73.33 |

### 10.4 收益边界

- eager 和普通 Flash 没有启用两项数值融合或 GPU 元数据更新，不计为优化收益。它们的微小正负变化仍完整保留；本次测量没有证明这些路径获得加速。
- Graph 是稳态 Decode 收益最明确的路径。combined 同时包含编译和异步执行，调度、CPU 事件和 Prefill 占比随形状变化，不承诺所有负载相同增幅。
- cold/编译与 capture 代价和稳态吞吐分别列出，不能用稳态加速覆盖启动开销。没有在不同模型、长输出、高并发或网络服务下外推收益。
- 五次重复的中位数用于本机对照，不是显著性检验。小幅单项差异可能受计时噪声影响，不能将所有正数都解释成稳定贡献。

最终执行源码 SHA-256：`54adac281b8f2b842adb7e022a06978d361fcc5c47000c504927f0ab72e032cb`。
benchmark SHA-256：`f0e8c758b33fac9d2749b23ec8c081dc31e2fc8f6235b3278e4305eb6abb0596`。

原始数据：[基线](../../../benchmarks/reports/pr-0010/before-execution.json)、[当前](../../../benchmarks/reports/pr-0010/after-execution.json)、[校验与对比](../../../benchmarks/reports/pr-0010/comparison.json)。

## 11. 单项贡献与采用决定

消融比较固定当前源码，每次只关闭一个功能。百分比为全开吞吐 / 关闭单项吞吐 − 1；收益相互依赖，不能相加。每组五次稳态测量；同形状输出 hash 和实际计算工作量必须一致。

### 11.1 `gpu_metadata`

| 模式 / 输入 / batch / 场景 | 全开 tok/s | 关闭本项 tok/s | 全开相对关闭本项 |
|---|---:|---:|---:|
| fast / 128 / 1 / single | 54.55 | 55.25 | -1.28%（不适用） |
| fast / 128 / 4 / batch | 210.77 | 213.76 | -1.40%（不适用） |
| fast / 128 / 4 / staggered | 162.97 | 164.69 | -1.05%（不适用） |
| fast / 512 / 1 / single | 54.50 | 54.81 | -0.56%（不适用） |
| fast / 512 / 4 / batch | 185.47 | 186.36 | -0.48%（不适用） |
| fast / 512 / 4 / staggered | 163.36 | 164.38 | -0.62%（不适用） |
| graph / 128 / 1 / single | 370.48 | 355.35 | +4.26% |
| graph / 128 / 4 / batch | 1346.71 | 1294.48 | +4.03% |
| graph / 128 / 4 / staggered | 740.25 | 723.69 | +2.29% |
| graph / 512 / 1 / single | 367.50 | 352.34 | +4.30% |
| graph / 512 / 4 / batch | 860.62 | 839.89 | +2.47% |
| graph / 512 / 4 / staggered | 721.04 | 707.11 | +1.97% |
| combined / 128 / 1 / single | 372.48 | 348.98 | +6.73% |
| combined / 128 / 4 / batch | 1356.74 | 1285.89 | +5.51% |
| combined / 128 / 4 / staggered | 700.49 | 682.42 | +2.65% |
| combined / 512 / 1 / single | 362.24 | 343.65 | +5.41% |
| combined / 512 / 4 / batch | 804.69 | 782.36 | +2.85% |
| combined / 512 / 4 / staggered | 664.65 | 649.83 | +2.28% |

Graph 六种形状的本项贡献区间：**+1.97%～+4.30%**。
采用决定：保留于 Graph/combined 的稳定 Decode。fast 的配置没有启用此路径，表中差异仅是不同测量时段的波动，不计为贡献；普通执行和 compile 路径不启用。

### 11.2 `fused_norm_rope`

| 模式 / 输入 / batch / 场景 | 全开 tok/s | 关闭本项 tok/s | 全开相对关闭本项 |
|---|---:|---:|---:|
| fast / 128 / 1 / single | 54.55 | 41.27 | +32.15% |
| fast / 128 / 4 / batch | 210.77 | 155.31 | +35.71% |
| fast / 128 / 4 / staggered | 162.97 | 121.16 | +34.51% |
| fast / 512 / 1 / single | 54.50 | 41.63 | +30.93% |
| fast / 512 / 4 / batch | 185.47 | 137.58 | +34.81% |
| fast / 512 / 4 / staggered | 163.36 | 118.82 | +37.48% |
| graph / 128 / 1 / single | 370.48 | 296.69 | +24.87% |
| graph / 128 / 4 / batch | 1346.71 | 1074.17 | +25.37% |
| graph / 128 / 4 / staggered | 740.25 | 579.73 | +27.69% |
| graph / 512 / 1 / single | 367.50 | 293.79 | +25.09% |
| graph / 512 / 4 / batch | 860.62 | 682.70 | +26.06% |
| graph / 512 / 4 / staggered | 721.04 | 570.05 | +26.49% |
| combined / 128 / 1 / single | 372.48 | 321.90 | +15.71% |
| combined / 128 / 4 / batch | 1356.74 | 1162.76 | +16.68% |
| combined / 128 / 4 / staggered | 700.49 | 652.32 | +7.39% |
| combined / 512 / 1 / single | 362.24 | 317.73 | +14.01% |
| combined / 512 / 4 / batch | 804.69 | 749.42 | +7.37% |
| combined / 512 / 4 / staggered | 664.65 | 639.36 | +3.96% |

Graph 六种形状的本项贡献区间：**+24.87%～+27.69%**。
采用决定：保留于 fast-ops。相较其他候选，该融合在 Graph 路径贡献明确，且不改变 Q/K 头布局、位置编码或缓存协议。

### 11.3 `fused_add_norm`

| 模式 / 输入 / batch / 场景 | 全开 tok/s | 关闭本项 tok/s | 全开相对关闭本项 |
|---|---:|---:|---:|
| fast / 128 / 1 / single | 54.55 | 52.59 | +3.73% |
| fast / 128 / 4 / batch | 210.77 | 204.88 | +2.87% |
| fast / 128 / 4 / staggered | 162.97 | 158.96 | +2.52% |
| fast / 512 / 1 / single | 54.50 | 53.13 | +2.57% |
| fast / 512 / 4 / batch | 185.47 | 179.24 | +3.48% |
| fast / 512 / 4 / staggered | 163.36 | 158.94 | +2.78% |
| graph / 128 / 1 / single | 370.48 | 361.10 | +2.60% |
| graph / 128 / 4 / batch | 1346.71 | 1302.85 | +3.37% |
| graph / 128 / 4 / staggered | 740.25 | 718.98 | +2.96% |
| graph / 512 / 1 / single | 367.50 | 358.51 | +2.51% |
| graph / 512 / 4 / batch | 860.62 | 835.75 | +2.98% |
| graph / 512 / 4 / staggered | 721.04 | 704.08 | +2.41% |
| combined / 128 / 1 / single | 372.48 | 364.71 | +2.13% |
| combined / 128 / 4 / batch | 1356.74 | 1307.59 | +3.76% |
| combined / 128 / 4 / staggered | 700.49 | 693.63 | +0.99% |
| combined / 512 / 1 / single | 362.24 | 360.46 | +0.49% |
| combined / 512 / 4 / batch | 804.69 | 785.78 | +2.41% |
| combined / 512 / 4 / staggered | 664.65 | 677.16 | -1.85% |

Graph 六种形状的本项贡献区间：**+2.41%～+3.37%**。
采用决定：保留于 fast-ops；Graph 路径可测贡献为主要依据。其他形状若出现零收益或回退，按表保留，不宣称每个形状独立受益。

### 11.4 路径确实执行与资源归还

128-token、batch 4、32 输出的 Graph 稳态 trial：Prefill 512 tokens，Decode 124 tokens，Graph replay 31 次；metadata 重建 2 次，GPU 更新 30 次，直接使用 Graph static inputs replay 30 次。

关闭 metadata 时更新与 direct replay 计数均为 0；Prefill/Decode/Graph 工作量和输出保持一致。计数证明路径进入，采用决定仍以消融性能为依据。每个 trial 终态无 Worker/Runtime 活跃请求、无 reserved 页面，64 个 KV block 均回收。

三项原始消融和逐条校验结果见 [ablation-summary.json](../../../benchmarks/reports/pr-0010/ablation-summary.json)。未采纳的 staging、padding、回传复用和新权重布局见第 6 节；它们不保留在执行代码，也不计入正式加速。

## 12. 人工审阅记录

| 审阅点 | 检查与处理 |
|---|---|
| 正式基线正确性 | 固定阶段 8 `2950cad`；更早 checkout 和不匹配脚本的探索结果均不进入正式对比 |
| pinned staging 在 DMA 前被覆盖 | 删除该原型；稳定 metadata 更新完全在 GPU 上执行 |
| Graph static inputs 的别名 | 只在有效、连续的 Decode 状态下引用；变化边界重建再复制，按同一 stream 顺序更新和 replay |
| 旧 sampled token / 退休 ID 复用 | 请求顺序、cached_tokens、页表同时匹配；退休/抢占清空引用；真实模型测试覆盖 |
| 页增长和共享页回收 | 每轮仍执行 reserve 和 Plan 验证；变更物理页表后不能复用旧 signature |
| 恢复强制历史输入 | cached_tokens 未到 prefill_end 时禁用快速元数据路径 |
| Norm/RoPE 舍入 | 保留 norm 输出、乘法和 residual sum 的低精度舍入边界；FP16/BF16 对照 |
| compile 首次注册 | 初始化时注册自定义算子；提供 fake 实现 |
| metadata 生命周期增长 | 每个 Runtime 只保留一组稳定状态，Graph 缓存仍按 batch；终态和 close 清理；复用既有百请求回归 |
| 消融和正式数据可信性 | 同脚本、源码指纹、固定工作量、输出 hash、实际计时、终态 KV 检查；保留无收益项的决定 |

本记录是本次开发者的人工自审和自动测试结果，不声称已获得独立第三方审阅。

## 13. 交付与局限

原始结果位于 `benchmarks/reports/pr-0010/`。主分支只接收一个最终功能 commit，PR 编号和本文作为索引。

本阶段降低单卡 Decode 的准备和执行开销，未增加 swap、分布式执行或网络传输。冷启动、长 Prefill 和 CPU 成本占比较高的负载不保证加速。输入固定且结果一致的本地 benchmark 不能替代生产服务延迟或多机吞吐测试。下一阶段仍按路线图进入采样、流式生成和服务接口。
