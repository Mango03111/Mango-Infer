# Mango-Infer 开发路线与进度

本文档定义 Mango-Infer 的当前架构边界、已完成基线和后续开发计划。后续每个功能阶段都使用独立分支、独立 PR；阶段分支整理为一个最终功能 commit，PR 最终以一个 commit 合入 `master`，可使用 squash merge，或将已压缩为单提交的分支 fast-forward 合入。

## 当前定位

Mango-Infer 当前首先面向单卡 Qwen3 推理，并逐步扩展到 MoE、多卡执行、量化和最终的 Prefill/Decode 分离与 KV Cache 传输调度。

当前已完成的单卡链路：

```text
统一 CLI
  → Engine
  → EngineCore
  → Scheduler
  → SingleGPUWorker
  → SingleGPURuntime
  → Paged KV Cache
  → Prefill / Decode
  → 输出和指标
```

后续开发顺序遵循：

```text
稳定性
  → 调度解耦
  → 本地前缀缓存
  → KV 容量管理
  → GPU 执行优化
  → 采样和流式输出
  → MoE
  → TP / PP / DP
  → FP8 / NVFP4
  → PD 分离与 KV 传输
```

PD 分离、跨设备 KV Cache、网络感知调度和光交换适配固定为最后一个阶段。在此之前只维护本地单卡或多卡内部执行，不实现正式的 Prefill/Decode 跨设备传输链路。

## 开发和合并流程

每个后续阶段执行以下流程：

```text
master
  → 创建阶段分支
  → 创建 Draft PR
  → 开发和测试
  → 整理为一个最终功能 commit
  → 更新 PR 记录和 benchmark
  → Ready PR
  → squash merge 或单提交 fast-forward 合入 master
```

阶段分支命名使用：

```text
feature/<stage-purpose>
```

每个阶段的最终 PR 文档必须记录：

- 目标和问题定义；
- 具体功能和接口；
- 启动方式；
- CPU/GPU 测试命令；
- benchmark 配置和原始数据；
- 已知限制；
- PR 编号、基线 commit 和验证结果；最终提交通过 PR 的合入 commit 索引。

每个 commit 前至少执行：

```bash
PYTHONPATH=. python -m pytest -q
PYTHONPATH=. python -m compileall -q mango tests benchmarks
git diff --check
```

涉及 GPU 的阶段还必须执行真实模型 smoke test、输出正确性检查和性能测试。多卡阶段必须同时提供通信语义测试和实际多卡测试条件下的结果，不能用单卡模拟结果代替多卡性能结论。

## 已完成基线

### 阶段 0：仓库基础和接口

状态：**已完成**

内容：

- Python 包和基础工程配置；
- Engine、Request、Scheduler 基础接口；
- KVBlock、KVManager、KVLayout；
- KVTransport、LocalKVTransport；
- 基础架构文档和单元测试。

### 阶段 1：仓库术语清理

状态：**已完成**

分支：`master` 直接提交

内容：清理仓库中的外部来源描述，统一 Mango-Infer 自身的架构术语和文档表述。

### 阶段 2：单卡模型运行时

状态：**已完成并合入 master**

PR：[#1](https://github.com/Mango03111/Mango-Infer/pull/1)、[#2](https://github.com/Mango03111/Mango-Infer/pull/2)

内容：

- 本地模型和 tokenizer 加载；
- Qwen3 单卡原生前向；
- Prefill、Decode 和采样；
- Paged KV Cache；
- 连续 batching 和分块 Prefill；
- Attention 优化、编译、CUDA Graph 和异步 Decode；
- GPU 正确性测试和 benchmark。

### 阶段 3：Engine 控制与 Worker 执行

状态：**已完成并合入 master**

PR：[#3](https://github.com/Mango03111/Mango-Infer/pull/3)

内容：

- EngineCore、Executor、SingleGPUWorker 分层；
- Scheduler 到单卡 Runtime 的执行闭环；
- 请求完成、取消、失败和指标处理；
- Qwen3-0.6B 真实 GPU smoke test。

### 阶段 4：运行时与控制面集成

状态：**已完成并合入 master**

PR：[#5](https://github.com/Mango03111/Mango-Infer/pull/5)

内容：

- 统一 Engine API；
- 统一 CLI 和 JSON 输出；
- 单请求、连续请求和端到端 benchmark；
- 端到端 Engine 正确性测试；
- 启动方式、benchmark 和 PR 文档。

## 后续开发阶段

下表中的阶段 5～14 对应“当前缺口表”的相对阶段 1～10。这样既保留历史阶段 0～4，也避免阶段编号重复。

| 当前缺口表阶段 | 全局阶段 | 主题 | 分支 | 状态 |
|---:|---:|---|---|---|
| 1 | 5 | 单卡请求生命周期稳定化 | `feature/runtime-correctness` | 已完成，PR #6 |
| 2 | 6 | Scheduler 与设备执行解耦 | `feature/scheduler-planning` | 已完成，PR #7 |
| 3 | 7 | Hash/Radix 本地前缀缓存 | `feature/local-prefix-cache` | 已完成，PR #8 |
| 4 | 8 | KV 容量、回收、抢占和重计算 | `feature/kv-lifecycle` | 已完成，PR #9 |
| 5 | 9 | GPU 元数据和融合执行优化 | `feature/gpu-metadata-fusion` | 已完成，PR #10 |
| 6 | 10 | 采样、流式生成和服务接口 | `feature/streaming-sampling` | 已完成，PR #11 |
| 9 | 11 | MoE 单卡模型后端 | `feature/moe-model-backend` | 待开始 |
| 7 | 12 | TP / PP / DP 多卡执行 | `feature/distributed-execution` | 待开始 |
| 10 | 13 | FP8 / NVFP4 量化后端 | `feature/quantized-model-backend` | 待开始 |
| 8 | 14 | PD 分离、KV 传输和光交换调度 | `feature/pd-kv-transport` | 待开始 |

### 阶段 5：单卡请求生命周期稳定化

状态：**已完成开发与验证**。PR：[#6](https://github.com/Mango03111/Mango-Infer/pull/6)，以一个 commit fast-forward 合入主分支。

最终 commit：`fix: stabilize single GPU request lifecycle`

目标：修复当前已发现的完成事件重复和请求历史增长问题，建立可靠的单卡基线。

工作内容：

- Worker 对每个请求只发送一次终态事件；
- EngineCore 不重复累计完成、失败和取消指标；
- 已完成请求从 Worker、Runtime 和控制面活跃集合中移除；
- 统一 EOS、长度限制、取消、失败和关闭路径；
- 验证所有终态都会释放 KV 页面；
- 修正 benchmark 的模式映射、计时边界和计数统计；
- 增加长时间连续请求和异常路径测试。

验收：连续完成 100 个请求后，完成数为 100，未完成请求为 0，Worker 活跃请求数为 0，KV 空闲页面恢复到初始值。

验收结果：CPU 测试 64 passed、20 skipped；GPU 完整测试 83 passed、1 skipped。Eager、Graph 和异步 Decode 各完成 100 个连续请求，计数正确且 KV 全部回收。新增有界结果历史、显式释放和异常清理；benchmark 修正执行模式、计时和错峰到达场景。特性、复现命令及性能对比见 [PR #6 记录](pull_requests/0006-runtime-correctness.md)。

### 阶段 6：Scheduler 与设备执行解耦

状态：**已完成开发与验证**。PR：[#7](https://github.com/Mango03111/Mango-Infer/pull/7)，阶段分支和最终 PR 只保留一个功能 commit。

最终 commit：`refactor: separate scheduling plans from device execution`

目标：让 Scheduler 真正负责调度计划，让 Runtime/Worker 只负责执行。

工作内容：

- 引入 `SchedulePlan`；
- 描述 Prefill、Decode、请求 token 数、token budget、优先级和页面需求；
- 将当前 Runtime 内的准入和批次选择逻辑迁移到 Scheduler；
- Executor 接收计划并调用 Worker；
- Worker 返回执行结果和采样结果；
- 支持混合 Prefill/Decode、动态请求加入和取消；
- 保持单卡 `tp=1` 输出与阶段 5 一致。

验收：Scheduler 可以脱离 GPU 在 CPU 上生成确定性计划；替换调度策略不需要修改模型执行代码；KV 不足、取消和失败都有明确结果。

验收结果：CPU 测试 106 passed、23 skipped；GPU 完整测试 128 passed、1 skipped。默认 FIFO 和可替换优先级策略通过不可变 snapshot/plan 接入正式 Engine 链路；KV 不足排队、动态加入、取消、计划失效和异常清理均有覆盖。18 组真实模型性能对比输出 hash、计数和终态资源全部一致，吞吐变化为 −1.29%～+0.02%。接口、人工审阅记录、启动方式和原始 benchmark 见 [PR #7 记录](pull_requests/0007-scheduler-planning.md)。

本阶段不实现跨设备 KV 传输和 PD 分离。

### 阶段 7：Hash/Radix 本地前缀缓存

状态：**已完成开发与验证**。PR：[#8](https://github.com/Mango03111/Mango-Infer/pull/8)，阶段分支和最终 PR 只保留一个功能 commit。

最终 commit：`feat: add reusable prefix cache backends`

目标：实现本机跨请求前缀 KV 复用。

工作内容：

- 支持 `none`、`hash`、`radix` 后端；
- 为完整 KV block 保存 token 区间和哈希元数据；
- 支持共享前缀、分叉前缀和引用计数；
- 支持冷页面淘汰、索引失效和缓存重新获取；
- Scheduler 记录 prefix hit tokens、saved prefill tokens 和 hit ratio；
- 与阶段 8 的 KV 容量管理衔接。

验收：相同前缀的后续请求跳过已计算部分；共享页面不会被提前释放；回收后的旧 KV 不会再次命中；缓存路径和无缓存路径输出一致。

验收结果：CPU 测试 177 passed、41 skipped；GPU 完整测试 217 passed、1 skipped。none/hash/radix 已接入 Engine、CLI 和 Scheduler Plan，支持完整页面共享、引用计数、冷页淘汰与索引失效；100 次缓存容量压力及异常/异步终态路径均通过。36 组阶段 6 基线与 108 组阶段 7 workload 的对应输出全部一致，累计 432 次性能测量。1024-token、batch 4、Graph 重复前缀从约 329 提升到 641 tok/s，Prefill 计算量减少 75%，TTFT 约下降 73%；冷请求和短负载不保证收益。完整特性、审阅及前后性能对比见 [PR #8 记录](pull_requests/0008-local-prefix-cache.md)。

### 阶段 8：KV 容量、回收、抢占和重计算

状态：**已完成开发、正确性验证和性能测试**。PR：[#9](https://github.com/Mango03111/Mango-Infer/pull/9)，阶段分支 `feature/kv-lifecycle`，最终 PR 只保留一个功能 commit。

最终 commit：`feat: add KV capacity management and preemption`

目标：使 KV 管理可以支撑长期运行和高并发请求。

工作内容：

- 根据模型权重、CUDA Graph 和显存比例自动估算 KV 容量；
- 支持固定 block 数和显存比例配置；
- 统计 KV 使用率、水位、等待时间和页面回收；
- KV 不足时支持排队、拒绝、抢占和重新 Prefill；
- 支持请求优先级、最大等待时间和 deadline；
- 统一错误路径、取消路径和超时路径的页面释放；
- 防止 Scheduler 长时间返回空计划而静默死循环。

验收：KV 不足能给出明确原因；抢占后输出和无抢占路径一致；失败、取消、超时和关闭都不泄漏页面；页面利用率和抢占次数可以被 benchmark 记录。

验收结果：CPU 完整回归 230 passed、55 skipped；GPU 完整回归 284 passed、1 skipped。基线 36 组与当前实现 72 组共 324 次测量，输出 hash、实际计算工作量和终态 KV 资源检查全部通过；自动容量、单请求拒绝和超时 smoke 均通过。性能明细见 [PR #9 记录](pull_requests/0009-kv-lifecycle.md)。

### 阶段 9：GPU 元数据和融合执行优化

状态：**已完成开发、审阅与验证**。PR：[#10](https://github.com/Mango03111/Mango-Infer/pull/10)；阶段分支 `feature/gpu-metadata-fusion`，以一个功能 commit 交付。

最终 commit：`perf: optimize GPU execution and metadata updates`

目标：减少 Python 调度、GPU 输入准备和算子提交开销。

工作内容：

- 预分配 batch、slot mapping、block table、length 和 position 缓冲区；
- 减少每步 Python list 到 GPU tensor 的构造；
- 将稳定 Decode 元数据更新移动到 GPU；
- 增加 Q/K Norm + RoPE 和 residual + RMSNorm 融合路径；
- 优化 QKV、gate/up 投影权重布局；
- 完善 CUDA Graph batch bucket 和 padding；
- 优化异步 token 回传；
- 统一 eager、FlashAttention、compile 和 Graph 输入协议。

验收：各执行模式输出 hash 一致；记录 TTFT、TPOT、端到端延迟、吞吐、显存和首次 Graph capture 成本；优化后长期请求不会产生额外历史增长。

验收结果：CPU 回归（CUDA 不可见）246 passed、64 skipped；GPU 完整回归 309 passed、1 skipped。正式对照和逐项消融覆盖 126 组、630 次稳态测量，逐组验证输出、实际工作量、计时和 KV 归还。Graph 六种形状吞吐提升 30.70%～31.85%；普通 eager/Flash 未证明稳定收益。graph/combined 各 100 次请求验证历史有界、页面归还和显存稳定。

实际保留：稳定 Decode 的 GPU 元数据与 Graph static inputs 复用、Q/K Norm + RoPE 融合、residual + RMSNorm 融合。元数据优化仅在 Graph 路径启用；QKV/gate-up 已有布局沿用。pinned staging、Graph padding、异步回传复用和新投影布局未获得足够收益或安全实现依据，没有加入最终执行代码。全部计划点、采用/撤回理由、完整性能表、单项消融和边界见 [PR #10 详细记录](pull_requests/0010-gpu-execution.md)。

### 阶段 10：采样、流式生成和服务接口

状态：**已完成开发、人工自审和验收**；[PR #11 开发与验收记录](pull_requests/0011-sampling-streaming.md)，全阶段通过一个功能 commit 交付。

最终 commit：`feat: add sampling and streaming generation`

目标：完善统一请求接口和交互式输出能力。

工作内容：

- 引入统一 `SamplingParams`；
- 支持 greedy、temperature、top-k、top-p、min-p、ignore-eos 和 max tokens；
- 增加 `generate_stream()` 和逐 token 输出；
- 支持异步提交、取消和终态通知；
- 尽可能将采样放在 GPU，避免不必要的同步；
- 统一离线 API、CLI 和服务适配层的输出协议。

验收：流式和批量输出 token 一致；混合采样参数请求互不影响；取消可以及时回收 KV；服务层不会阻塞 Scheduler。

验收结果：CPU 287 passed、69 skipped；GPU 355 passed、1 skipped。greedy 前后完整对照 72 组、新接口/过滤采样 16 组共 440 次稳态测量，另做 before/after/after/before 交错复测 100 次；输出、工作量、计时、KV 回收与源码指纹检查通过。性能变化和接口开销完整保留，不把功能增加计为吞吐优化。

统一 SamplingParams、请求级 device RNG、同步流式、单所有者线程 AsyncEngine、有界队列和最小 ASGI JSON/NDJSON 已接入；CLI 支持流式 JSONL。真实 HTTP 的并发客户端/断连、独立 CLI 与 100 次混合采样异步请求验证通过。非法 admission 独立 REJECTED，实际执行错误继续沿用 fail/fence；详细契约、人工审阅、负面结果和原始数据见 PR #11 记录。


### 阶段 11：MoE 单卡模型后端

最终 commit：`feat: add mixture of experts model backend`

目标：在稳定的单卡 Engine、调度和 KV 基础上优先接入 MoE。

工作内容：

- MoE 配置、权重映射和完整性检查；
- Router、Top-k 专家选择和 shared expert；
- 本地专家计算和 token dispatch/combine；
- 将 MoE 接入统一 Engine、Paged KV Cache、连续 batching 和采样接口；
- 明确动态专家路由与 CUDA Graph、compile 的兼容限制；
- 为后续专家并行保留清晰的专家执行边界。

验收：单卡 MoE 可以完成 Prefill/Decode；Router、Top-k 和专家层有单元测试；端到端输出与参考结果满足误差阈值；显存、吞吐和专家负载可以记录。

MoE 阶段优先于 TP/PP/DP、量化和 PD 分离。

### 阶段 12：TP / PP / DP 多卡执行

最终 commit：`feat: add tensor pipeline and data parallel execution`

目标：扩展模型和请求执行的多卡能力。

工作内容：

- TP：列并行、行并行、词表并行、Attention head 切分和 NCCL 集合通信；
- PP：模型层切分、hidden/residual 通信和不均匀 stage；
- DP：多 Engine 副本、请求分发、负载统计和结果聚合；
- 单卡 `tp=1, pp=1, dp=1` 与多卡统一 Engine 接口；
- 增加进程生命周期、通信异常和资源回收。

验收：两卡 TP、两卡 PP 数值正确；DP 请求隔离且聚合吞吐可测；通信语义测试和实际多卡测试分开记录；无多卡硬件时不宣称多卡性能。

### 阶段 13：FP8 / NVFP4 量化后端

最终 commit：`feat: add quantized linear execution backends`

目标：在模型执行和多卡接口稳定后降低权重及激活开销。

工作内容：

- FP8 权重和激活缩放；
- NVFP4 block scale；
- 量化 Linear 自动替换；
- 权重检查、误差统计和显存测量；
- 验证量化与 TP、CUDA Graph、compile 的组合约束；
- 对比加载峰值显存、稳态显存、吞吐和输出误差。

验收：Linear、logits 和端到端输出均有误差阈值；小 batch 启动开销单独记录；低精度位宽变化不直接等同于性能提升。

### 阶段 14：PD 分离、KV 传输和光交换调度

最终 commit：`feat: add prefill decode KV transport scheduling`

目标：在前述模型、调度、多卡和量化能力稳定后，最后实现 PD 分离与网络感知 KV Cache 调度。

工作内容：

- 将 Prefill Worker 和 Decode Worker 分离；
- 将 `KVTransport` 从元数据状态机扩展为实际 KV 张量传输；
- 支持 GPU P2P、NCCL、pinned CPU staging 和可控模拟网络；
- 增加传输队列、优先级、带宽、时延、deadline、取消和重试；
- Scheduler 根据 KV 传输状态安排 Decode；
- 实现计算与 KV 传输重叠；
- 增加 block 版本、序列号、校验和和失败恢复；
- 为光交换网络控制器保留独立适配接口；
- 没有光交换硬件时，通过模拟器完成可重复调度测试。

目标状态机：

```text
KV_READY
  → TRANSFER_QUEUED
  → TRANSFERRING
  → TRANSFERRED
  → DECODE_READY
  → DECODING
```

验收：本地模拟传输和真实 P2P/NCCL 传输的输出一致；传输中的取消、超时和失败不泄漏页面；带宽和时延会影响调度顺序；GPU 计算与 KV 传输可以并行；光交换适配接口可以替换底层网络实现。

这是整个后续计划的最后阶段。PD 分离、跨设备 KV Cache 和网络感知 KV 调度在阶段 14 之前不进入正式实现。

## 当前缺口与阶段映射

| 当前缺口 | 全局阶段 |
|---|---:|
| 完成事件重复、请求历史不清理 | 阶段 5 |
| Scheduler 与 Runtime 耦合 | 阶段 6 |
| Hash/Radix 前缀缓存 | 阶段 7 |
| KV 页面共享与回收 | 阶段 7～8 |
| 抢占、重计算、显存预算 | 阶段 8 |
| GPU 元数据更新和融合算子 | 阶段 9 |
| top-k/top-p/min-p 采样 | 阶段 10 |
| 流式生成和服务接口 | 阶段 10 |
| MoE | 阶段 11 |
| TP | 阶段 12 |
| PP | 阶段 12 |
| DP | 阶段 12 |
| FP8/NVFP4 | 阶段 13 |
| 实际 KV 张量传输 | 阶段 14 |
| PD 分离 | 阶段 14 |
| 光交换网络调度接口 | 阶段 14 |

## 阶段完成标准

完成阶段 14 后，Mango-Infer 应具备：

```text
统一 Engine / CLI
  → Scheduler 生成执行计划
  → Executor / Worker 执行
  → 稠密模型和 MoE 后端
  → Paged KV Cache 与本地前缀缓存
  → KV 容量管理、抢占和回收
  → 单卡和 TP / PP / DP 多卡执行
  → FP8 / NVFP4 量化路径
  → Prefill / Decode 分离
  → 实际 KV Cache 传输
  → 带宽 / 时延感知调度
  → 光交换网络适配接口
```
