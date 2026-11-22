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
  → 在线接口、日志、指标与容器部署（10.1～10.7）及启动参数扩展（10.5.2～10.5.3）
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

下表中的整数阶段 5～14 对应“当前缺口表”的相对阶段 1～10。阶段 10 与阶段 11 之间插入 10.1～10.7 在线服务小阶段，以及 10.5.2～10.5.3 启动参数和 Docker 运行时扩展阶段，历史阶段和 MoE 等后续整数阶段不重新编号。每个小阶段分别创建分支和 Draft PR，各以一个最终功能 commit 合入。

| 当前缺口表阶段 | 全局阶段 | 主题 | 分支 | 状态 |
|---:|---:|---|---|---|
| 1 | 5 | 单卡请求生命周期稳定化 | `feature/runtime-correctness` | 已完成，PR #6 |
| 2 | 6 | Scheduler 与设备执行解耦 | `feature/scheduler-planning` | 已完成，PR #7 |
| 3 | 7 | Hash/Radix 本地前缀缓存 | `feature/local-prefix-cache` | 已完成，PR #8 |
| 4 | 8 | KV 容量、回收、抢占和重计算 | `feature/kv-lifecycle` | 已完成，PR #9 |
| 5 | 9 | GPU 元数据和融合执行优化 | `feature/gpu-metadata-fusion` | 已完成，PR #10 |
| 6 | 10 | 采样、流式生成和服务接口 | `feature/streaming-sampling` | 已完成，PR #11 |
| — | 10.1 | 流式输出与终端体验 | `feature/stream-output` | 已完成，PR #12 |
| — | 10.2 | 标准在线接口与对话输入 | `feature/openai-serving` | 已完成，PR #13 |
| — | 10.3 | 统一日志与请求触发的在线统计 | `feature/service-logging` | 已完成，PR #16 |
| — | 10.4 | 在线指标与真实 HTTP benchmark | `feature/serving-observability` | 已完成，PR #17 |
| — | 10.5 | 统一启动配置与 Docker 部署 | `feature/docker-serving` | 已完成，PR #18 |
| — | 10.5.1 | Docker 运行时通用化 | `feature/docker-runtime-hardening` | 已完成，PR #19 |
| — | 10.5.2 | 统一启动参数与 vLLM 风格兼容层 | `feature/launch-parameter-foundation` | 已合入（PR #21） |
| — | 10.5.3 | 手动 Docker 构建、GPU 运行与验证 | `feature/parameterized-docker-runtime` | 已完成（PR #22） |
| — | 10.6～10.7 | 服务探针与 HTTP 控制 | `feature/service-probes-controls` | 已完成，PR #20 |
| 9 | 11 | MoE 单卡模型后端 | `feature/moe-model-backend` | 已完成，PR #23 |
| 7 | 12 | TP / PP / DP 多卡执行 | `feature/distributed-execution` | 开发完成，PR #24；性能补充 PR #25 |
| 10 | 13 | FP8 / NVFP4 量化后端 | `feature/quantized-model-backend` | 单卡 FP8 已实现（PR #27）；NVFP4、MoE 与多卡待补 |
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


### 阶段 10.x：在线服务能力补充计划

状态：**阶段 10.1～10.5 已完成（PR #12、#13、#16、#17、#18）**。阶段 10.6～10.7 已完成（PR #20）。阶段 10.5.2～10.5.3 已完成（PR #21、#22）。下一阶段为阶段 11 的 MoE 单卡模型后端。

目标：在现有单卡 Engine、采样、AsyncEngine 和本地缓存基础上，完善在线调用、流式阅读、请求诊断、在线观测和容器启动。功能参考 vLLM 的常用文本服务接口、增量流式、日志、指标与容器部署方式；实施时在各 PR 记录中注明具体参考版本或 commit、采用内容和适配边界。

目录遵循 [仓库与架构规划](../architecture/ARCHITECTURE_PLAN.md)：

| 位置 | 本轮职责 |
|---|---|
| `mango/entrypoints/cli.py` | 命令入口、参数与终端输出 |
| `mango/entrypoints/api_server.py` | 共用 ASGI 应用、服务生命周期与入口组装 |
| `mango/entrypoints/openai/` | 文本服务协议、请求校验、完整响应与 SSE 适配 |
| `mango/engine/` | 统一输入、生成、取消和内部流式状态 |
| `mango/models/tokenizer.py` | 对话模板、模板参数和分词语义 |
| `mango/utils/logging.py` | 日志配置、级别、格式及输出通道 |
| `mango/observability/` | 指标口径、请求事件、统计快照和周期摘要 |
| `configs/serving/` | 服务启动配置与本机示例 |
| `examples/serving/` | 文本流、HTTP 与标准客户端示例 |
| `benchmarks/end_to_end/`、`benchmarks/throughput/` | 真实 HTTP、并发及接口开销对比 |
| `docker/`、`scripts/` | 运行/开发镜像、Compose 与启动辅助 |
| `tests/unit/`、`tests/integration/`、`tests/e2e/` | 协议、生命周期、真实模型与部署验证 |

以上是逐阶段落地的目标位置，不一次性创建占位实现。HTTP 协议类型限制在 entrypoints；日志和指标不反向决定 Scheduler 的调度策略，沿用既有控制面与计算面边界。

各小阶段共同执行既定贡献流程：从最新 master 创建独立分支和 Draft PR；开发、审阅、正确性和性能验收后，整理为一个最终功能 commit；在同一 commit 更新本文状态、PR 索引及 `docs/development/pull_requests/` 下的 PR 编号记录；原始结果存入 `benchmarks/reports/`。实际 PR 编号以创建结果为准，不预占编号。

从 10.1 起固定最小真实 HTTP 对照负载，逐阶段比较上一主分支与当前实现；10.4 再扩展为通用压测工具。每阶段记录功能、采用/未采用方案、使用方式、基线、输出与资源正确性、收益、开销和已知限制。接口功能按正确性和需求验收；性能优化必须有测量依据，未证明有效的优化原型不加入最终实现，不将功能增加计为吞吐提升。

### 阶段 10.1：流式输出与终端体验

状态：**已完成开发、自审和验收**；[PR #12 特性、兼容与真实 HTTP 对照](pull_requests/0012-stream-output.md)。通过一个最终功能 commit 交付。

分支：`feature/stream-output`

最终 commit：`feat: improve streaming output and terminal rendering`

目标：让终端能直接阅读逐步生成的回答，并减少流式响应重复携带历史文本的成本。

工作内容：

- 分离内部 StreamOutput 状态与对外传输对象；内部可保留完整文本和替换 offset，对外默认传递精简增量，避免每块重发累计全文。
- 为现有 NDJSON 提供明确的协议版本或兼容选项，给出旧客户端迁移方式；不静默改变字段含义。
- CLI 提供明确的文本流与 JSONL 模式；文本模式渲染正文，JSONL 模式保留机器可解析事件，日志与结果分通道。
- 提供可配置的 token 合并发送策略，说明首块、合并块与最终 flush 规则，比较响应块数量、带宽、TTFT 和延迟。
- 明确可回写 offset 的 NDJSON 与只能追加正文的 SSE 的边界；完整终态快照不得直接作为新的追加正文发送。慢消费者的重置或错误结束按协议处理，不造成重复输出。
- 覆盖中文未完成字节、特殊 token、文本回写、空增量、最后一块 flush、单次终态、提前取消与背压。
- 测量反复 decode 完整生成序列的 CPU 成本；仅在稳定前缀、输出正确性和长输出基准证明收益后保留增量解码优化。
- 增加 `examples/serving/` 客户端示例和最小真实 HTTP 对照，供后续阶段持续使用。

主要位置：`mango/engine/stream.py`、`mango/entrypoints/cli.py`、服务输出适配与 `examples/serving/`。

验收：流式重建与同参数完整生成的 token/text 一致；Unicode、回写和慢消费者场景无重复或丢失；CLI 可直接阅读且 JSONL 可解析；真实 HTTP 记录响应字节、块数量、CPU 开销、TTFT 和完成延迟；比较短/长输出及不同合并粒度。协议压缩效果与模型执行吞吐分开报告。

### 阶段 10.2：标准在线接口与对话输入

状态：**已完成开发与验证**；PR：[#13](pull_requests/0013-openai-serving.md)。

分支：`feature/openai-serving`

最终 commit：`feat: add compatible text generation endpoints`

目标：提供定义明确的常用文本服务兼容子集，统一对话、模板、采样、完整响应和 SSE。

工作内容：

- 在 `mango/entrypoints/openai/` 实现 `/v1/models`、`/v1/chat/completions`、`/v1/completions`，支持完整响应和 SSE、结束事件及错误事件。
- 支持 system/user/assistant 文本 messages，通过统一输入处理接口渲染 chat template；多轮上下文由客户端提供，原始 completion prompt 保持原始文本语义，避免重复套模板。
- 增加服务模型别名、请求 ID、usage、finish reason，以及已有 SamplingParams 的协议映射；明确默认值、参数覆盖及不支持字段的错误。
- 提供服务默认及请求级 thinking 配置，向 tokenizer 传递模板参数；本机 Qwen3 示例明确提供关闭 thinking 的用法。为 Qwen3 定义思考内容与正文的解析边界，覆盖跨块标签，不将未实现的其他解析器宣称为已支持。
- 增加 stop、stop_token_ids，处理跨响应块停止条件及最终 usage，避免将停止字符串提前泄漏到不可回写的 SSE 正文。
- 规范非法模型、上下文超限、容量拒绝、执行失败和超时；响应头发送前使用明确 HTTP 错误，开流后使用协议内错误并只终止一次。
- 首期限定纯文本、单候选 n=1，明确拒绝未实现的多候选、多模态和工具调用能力，提供兼容范围表。
- 拆分服务解析器与离线 CLI；服务默认生成参数和运行时配置分开，消除接受但不起作用的离线参数，保留现有入口的明确兼容路径。
- 沿用 Engine 所有者线程、取消与回收契约；协议转换不直接访问跨线程 Runtime 状态。

主要位置：`mango/entrypoints/api_server.py`、`mango/entrypoints/openai/api_server.py`、`mango/entrypoints/openai/protocol.py`、Engine 统一输入接口与 `mango/models/tokenizer.py`。

验收：标准客户端的完整与流式文本调用通过；messages、原始 completion、模板参数、thinking、停止条件及 usage 有正确性覆盖；错误及断连不影响其他请求；SSE 无完整快照重复追加；同输入模板、采样和输出条件下测量协议适配开销。

### 阶段 10.3：统一日志与请求触发的在线统计

状态：**已完成开发与验证**；[PR #16 记录](pull_requests/0014-service-logging.md)

分支：`feature/service-logging`

最终 commit：`feat: add structured serving logs`

目标：使启动配置、请求行为和在线负载可以直接从日志判断；在线指标日志只在生成请求触发的活动期间输出。

工作内容：

- 在 `mango/utils/logging.py` 统一文本/JSON 格式、级别、访问日志和请求日志开关；Uvicorn、模型加载及依赖库提示使用清晰通道，不污染 CLI JSON/JSONL。
- 启动日志记录模型、dtype、物理/逻辑设备映射、实际 Attention/Graph/compile 配置、KV 容量、监听地址和后端回退；保留必要的版本不匹配及加载失败诊断。
- 贯通 HTTP 与 Engine 的请求标识，记录接收、完成、取消、拒绝、超时及失败事件；结束摘要包含输入/输出 token、耗时、结束原因和缓存命中。默认关闭正文日志，显式开启时支持截断。
- 在 `mango/observability/` 建立统计数据源与 CPU 快照，供请求日志、周期统计和 10.4 的指标导出共用；各层不得另起一套矛盾计数。
- 提供在线周期统计开关和可配置间隔，计划默认 1 秒；默认不逐 token 打日志，不新增 GPU 同步或逐 token GPU→CPU 拷贝。

**请求触发与静默规则（必须验收）：**

```text
启动完成、尚无生成请求：IDLE，不输出在线指标
  → 有效生成请求登记：输出首条统计，进入 ACTIVE
  → 存在待提交、待准入、排队或运行的生成请求：按统计间隔输出
  → 最后一个请求进入终态：输出最终汇总，回到 IDLE
  → 下一个有效生成请求登记：开启新的活动窗口
```

- 模型加载、启动配置、访问与异常日志按各自设置保留；本规则限制的是在线指标统计行，不要求屏蔽正常启动和错误诊断。
- 启动后不打印周期性零负载行；`/health`、`/metrics`、模型列表、无效路径以及校验未通过的请求不激活在线统计。
- 活动边界以已登记生成请求的生命周期为准，覆盖等待提交、准入和调度；不能用 TCP 连接数或缓存驻留判断服务仍在推理。
- 最后一个请求结束时及时 flush 活动窗口的完成数、吞吐、缓存等统计；无论正常完成、取消、拒绝、超时或失败，终态只计一次。短于一个周期的请求也必须有最终统计，不漏掉整次请求。
- 进入 IDLE 后停止在线指标输出，统计任务等待新请求；不周期打印全零记录。下次请求到来时重新计算活动窗口吞吐，避免把两轮之间的空闲时长混入当前吞吐。
- 窗口计数重置不清空进程累计指标、前缀缓存或模型状态；请求在最后一次汇总附近到来时，不丢事件、不重复统计、不出现多个并行统计循环。
- 活动期间关闭服务时输出一次最终汇总并停止任务；从未收到生成请求的服务关闭时不额外生成在线统计记录。

**在线统计字段与口径：**

| 字段 | 口径 |
|---|---|
| Running / Waiting | 来自调度状态，明确待提交、待准入与 Runtime 等待队列的边界，避免遗漏或重复计数 |
| Prompt throughput | 窗口内实际 Prefill 计算量除以窗口时长；缓存复用和重计算分别说明 |
| Generation throughput | 窗口内已提交的生成 token 数除以窗口时长，不用字符数或未提交的异步候选替代 |
| Finished / Failed / Cancelled / Timed out / Rejected | 分别记录窗口增量和进程累计值，含超时在内的终态不得重复计数 |
| KV usage | 区分活跃请求占用与包含前缀缓存驻留的占用，记录容量与水位 |
| Prefix cache hit rate | 命中 token / 查询 token，提供窗口值和累计值；禁用显示 disabled，无查询窗口显示 N/A，不平均各请求命中率 |
| Preemptions / Recomputed tokens | 记录窗口增量和累计值，反映容量压力与重计算 |

主要位置：`mango/utils/logging.py`、`mango/observability/`、服务与 Engine 生命周期事件。

验收：使用可控时钟和捕获日志验证“无请求静默 → 请求触发 → 活动期间周期输出 → 最终汇总 → 空闲静默 → 再次触发”；覆盖极短请求、多个重叠请求、仅健康检查、无效请求、各终态和退出竞态。日志与指标数据一致、请求终态只记录一次、结果通道可解析；比较关闭日志、默认日志与 JSON 日志的真实 HTTP 开销。

### 阶段 10.4：在线指标与真实 HTTP benchmark

状态：**开发完成，待 PR 合并**

分支：`feature/serving-observability`

PR：[#17](https://github.com/Mango03111/Mango-Infer/pull/17)（最终合入一个 commit）

最终 commit：`feat: add serving metrics and online benchmarks`

目标：在 10.3 的统一数据源上完善可导出指标、在线延迟统计和真实网络对照工具，不重复实现周期日志。

工作内容：

- 在 `mango/observability/metrics.py` 统一 Counter、Gauge、Histogram，覆盖请求终态、运行/等待数量、输入/输出 token、KV 使用、缓存命中、抢占和重计算。
- 增加排队时间、TTFT、完成延迟和 TPOT 等统计，明确服务端与客户端、首个生成 token 与首段可见正文的边界；thinking、停止条件和合并发送不得混淆口径。
- 提供 Prometheus 导出，现有 JSON 指标通过明确兼容入口保留；导出和抓取不激活在线统计日志。
- 使用有界聚合与快照，日志和导出共享计数；请求 ID 用于日志，不作为指标标签；取样不得阻塞调度或新增 GPU 同步。
- 将 10.1 的最小真实 HTTP 对照扩展为通用工具，覆盖原生/标准接口、完整/流式、并发与请求到达率、长短输入输出、冷暖前缀、慢消费者、断连及超载。
- 同时记录响应字节、响应块数量、实际 token 数和失败原因；区分块间隔与 token 间隔，不把多 token 合并块的间隔直接当成逐 token ITL。
- 报告 req/s、输出 tok/s、TTFT/TPOT/完成延迟分布及样本量；冷启动、预热和稳态分别记录，不用少量 trial 冒充可靠的 tail latency。

主要位置：`mango/observability/metrics.py`、`mango/observability/serving.py`、`benchmarks/throughput/` 及对应测试。

当前实现：

- `ServingMetrics` 使用固定标签集合和固定延迟桶，统一保存 Counter、Gauge、Histogram；请求 ID 不进入指标标签。
- `/metrics` 保留原有 Engine JSON 字段，并在 `serving` 下增加请求终态、token、活动/等待、KV、前缀命中、抢占/重计算和延迟直方图。
- `/metrics/prometheus` 提供独立 Prometheus 文本导出；抓取指标不会启动或刷新请求触发的在线日志任务。
- TTFT 定义为服务端首次观察到生成 token 的时间；TPOT 为首 token 之后到完成的平均 token 间隔；客户端 HTTP 首字节/完成时间由 `benchmarks/throughput/online.py` 单独记录。
- 新的在线 benchmark 支持 native、Chat Completions 和 Completions，完整/流式、并发、到达间隔、长输入、慢消费者和提前断连；输出保存原始样本、字节数、块数、token 数和失败原因。
- 原始 smoke 报告保存在 `benchmarks/reports/pr-0017/`；这些数据用于验证工具和统计边界，不作为跨配置吞吐结论。

验收：客户端重建、统计算术与计数正确，结束后请求历史有界且 KV 正确回收；Prometheus 抓取与请求触发日志相互独立；按相同配置比较指标关闭/开启及上一版本的真实 HTTP 表现，保留负面结果和原始数据。

### 阶段 10.5：统一启动配置与 Docker 部署

状态：**已完成并合入 master**

分支：`feature/docker-serving`

最终 commit：`feat: add reproducible container serving`

PR：[#18](https://github.com/Mango03111/Mango-Infer/pull/18)（已合并）

目标：提供可复现的本机与容器启动方式，让端口、GPU、模型、日志和统计行为可配置且一致。

工作内容：

- 提供统一服务启动命令和 `configs/serving/` 示例，明确默认值、配置文件、CLI 的覆盖关系及请求参数边界；保留既有命令的明确兼容路径。
- 配置模型、设备、端口、运行时、日志级别/格式、在线统计开关/间隔及可选预热；启动时校验并打印实际生效配置。
- 构建 Mango-Infer 运行与开发镜像，固定经过验证的 Python、CUDA、PyTorch、FlashInfer 等依赖组合，记录依赖和镜像信息。
- 实现 `docker/Dockerfile`、`docker/Dockerfile.dev`、`docker/compose.yaml` 及根 `.dockerignore`；排除模型权重、本地虚拟环境、缓存和无关实验文件。
- 权重通过只读挂载使用，编译/模型工具缓存分别持久化；GPU、宿主机端口和模型位置均由环境变量配置，容器内统一使用可见设备的逻辑编号。
- 增加健康与就绪检查、可选预热、信号转发、SIGTERM 优雅退出和在途请求清理；避免容器停止后遗留模型进程。
- 提供启动、日志查看、停止及开发挂载说明；Docker 保持 10.3 的请求触发统计规则，不因健康检查周期性输出空载在线指标。

主要位置：`docker/`、`configs/serving/`、`scripts/` 和服务入口。

当前实现：

- `mango.entrypoints.config` 读取 `[service]` 与 `[runtime]` TOML 表，支持 `${NAME}` 和 `${NAME:-fallback}` 展开；未知表和键会在加载时拒绝，显式 CLI 参数覆盖配置文件值。
- `configs/serving/default.toml` 面向本机单卡，默认端口 8003、逻辑设备 `cuda:0`；`docker.toml` 监听 `0.0.0.0`，模型从 `/models` 只读挂载，宿主机模型路径和 GPU 编号由启动环境注入。
- 服务入口支持可选预热、启动时配置日志和 PID 文件；ASGI lifespan 先加载模型并完成预热，再报告 ready，关闭时等待在途请求清理并转发 SIGTERM。
- `scripts/mango-serve-start/stop/logs` 覆盖本机启动、优雅停止和日志跟踪；本机启动默认使用 tee 保存 stderr/stdout，容器场景使用 Docker logging driver。
- `docker/Dockerfile` 通过 `MANGO_EXTRAS` 选择 `serve` 或 `serve,optimized` 依赖；Compose 不包含宿主机路径或固定 GPU，使用 `MANGO_MODEL_DIR`、`MANGO_GPU_IDS` 和容器内 `cuda:0` 统一设备语义。
- Compose 显式配置只读模型挂载、Torch/Triton/Inductor/Hugging Face 缓存、IPC、共享内存、memlock、stack 和可覆盖的 NCCL 诊断参数。
- Docker 健康检查只请求 `/health`，不会触发请求到达后才输出的在线统计日志；预热请求也不计入在线请求统计。

验收：配置展开、未知键拒绝、服务预热和 lifespan 生命周期测试通过；镜像/Compose 文件完成静态校验，实际 GPU 镜像构建与容器吞吐需在具备 Docker GPU runtime 的节点执行。启动、流式接口、健康检查和停止流程应在相同模型与运行参数下分别记录宿主机和容器结果，容器化本身不作为性能提升结论。

### 阶段 10.5.1：Docker 运行时通用化

状态：**已完成并合入 master**

分支：`feature/docker-runtime-hardening`

最终 commit：`feat: harden generic docker runtime`

PR：[#19](https://github.com/Mango03111/Mango-Infer/pull/19)（已合并）

目标：删除宿主机路径和物理 GPU 固化，统一 GPU 可见性、优化依赖、缓存、共享内存、NCCL 和日志行为。

主要位置：`docker/Dockerfile`、`docker/compose.yaml`、`scripts/mango-serve-start`、`scripts/mango-serve-logs` 和 Docker 运行时测试。

验收：Compose 必须由外部注入模型目录，GPU 通过 `MANGO_GPU_IDS` 选择；默认优化依赖和配置匹配；Torch/Triton/Inductor/Hugging Face 缓存可持久化；共享内存和 NCCL 参数可覆盖；本机和容器日志路径清晰；不将宿主机路径、用户名和物理 GPU 编号写入仓库。

### 阶段 10.5.2：统一启动参数与 vLLM 风格兼容层

状态：**已合入 `master`**。[PR #21 参数映射、用法与验收记录](pull_requests/0021-launch-parameter-foundation.md)。

分支：`feature/launch-parameter-foundation`

最终 commit：`feat: add unified launch parameter foundation`

目标：建立可扩展的启动参数底座，将命令行、TOML 配置、环境变量和运行时配置收敛到同一套参数模型，并为已经实现的能力提供常用的 vLLM 风格参数别名。

工作内容：

- 明确参数优先级为 CLI、配置文件、环境变量和代码默认值，并让本地启动与容器启动使用同一套解析和校验逻辑。
- 保留当前 Mango-Infer 已实现的模型、设备、dtype、上下文长度、批大小、token budget、显存比例、KV 策略、前缀缓存、Attention、CUDA Graph、compile 和异步 Decode 参数。
- 增加已经有对应内部能力的兼容别名：`--max-model-len` 映射到 `--context-length`，`--max-num-seqs` 映射到 `--max-batch-size`，`--max-num-batched-tokens` 映射到 `--token-budget`，`--enable-prefix-caching` 映射到可用的本地前缀缓存后端。
- 对 `--dtype`、`--gpu-memory-utilization` 等已有同义参数统一解析，避免不同入口产生不同默认值和不同校验结果。
- 为暂未实现的能力建立清晰的能力校验和错误信息。`--tensor-parallel-size`、`--pipeline-parallel-size`、`--data-parallel-size`、`--kv-cache-dtype`、`--speculative-config`、`--tool-call-parser`、`--reasoning-parser` 和 `--enable-auto-tool-choice` 在对应后端完成前不得被静默接受。
- 启动时输出实际生效配置、参数来源、逻辑设备映射、后端选择和未启用的可选能力，便于排查别名覆盖和容器设备映射问题。
- 将参数解析、能力校验和运行时配置转换拆分为易测试的模块，为后续 MoE、TP/PP/DP、量化和工具调用增加参数时保留独立扩展点。
- 增加参数别名等价性、优先级、冲突参数、非法值和未实现参数的单元测试，并用现有单卡模型完成启动 smoke test。

验收：同一组有效配置通过 CLI、TOML 和环境变量得到一致的运行时配置；兼容别名与原参数产生相同的 Engine 行为；冲突和未实现参数在启动前给出明确错误；有效配置和实际设备映射会出现在启动日志；原有离线、HTTP 和服务启动方式继续可用。

提交流程：从最新 `master` 创建分支，先创建 Draft PR，完成开发、测试和审阅后压缩为一个最终功能 commit，再将该 PR 合入 `master`。PR 记录在 `docs/development/pull_requests/` 中保存实际 PR 编号、基线、参数映射、测试命令和限制。

### 阶段 10.5.3：手动 Docker 构建、GPU 运行与验证

状态：**已完成开发与服务镜像验收**。[PR #22 容器启动、GPU 验证和性能记录](pull_requests/0022-parameterized-docker-runtime.md)。本阶段依赖阶段 10.5.2，并以一个功能 commit 交付。

分支：`feature/parameterized-docker-runtime`

最终 commit：`feat: add parameterized docker runtime`

目标：将 Docker 构建和运行改为由使用者显式传入镜像、模型、GPU、端口、缓存和启动参数，仓库只提供通用默认值，不把特定宿主机、模型路径或物理 GPU 配置固化到代码中。

工作内容：

- 将 Docker 构建参数整理为可覆盖的通用接口，包括 `BASE_IMAGE`、`TORCH_INDEX`、`TORCH_VERSION` 和 `MANGO_EXTRAS`。默认构建只安装服务运行依赖，优化依赖通过显式参数启用；优化依赖安装路径必须处理 PyTorch 已存在的构建隔离问题。
- 删除 Compose 中固定的镜像标签、宿主机模型路径、物理 GPU 编号和本机缓存默认值。Compose 只消费用户显式传入的镜像、模型目录、GPU 选择、端口和缓存目录，缺少必须参数时直接报错。
- 统一 GPU 语义。宿主机通过 Docker GPU 设备选择暴露指定物理卡，容器内部只使用可见设备的逻辑编号，例如 `cuda:0`；避免 `gpus: all` 与 `NVIDIA_VISIBLE_DEVICES` 同时产生冲突的设备请求。
- 正确挂载模型、Torch、Triton、TorchInductor 和 Hugging Face 缓存，并保持模型权重只读；缓存位置可由用户传入，未传入的可选缓存使用容器内默认路径。
- 增加 `--ipc=host` 或等价共享内存配置、memlock 和 stack ulimit，以及可覆盖的 NCCL 运行时环境参数，保证单卡和后续多卡启动都能复用同一底座。
- 将当前已实现的启动参数接入容器底座，包括模型、host、port、dtype、上下文长度、批大小、token budget、显存比例、KV 策略、前缀缓存、Attention、CUDA Graph、compile 和异步 Decode；未实现的 TP/PP/DP、FP8/NVFP4、KV cache dtype、工具调用、多模态和 speculative 参数继续由能力校验明确拒绝。
- 保留用户手动追加 Mango-Infer 参数的入口，使后续实现新功能时只需增加参数定义、能力校验和运行时映射，不需要重新设计 Docker 启动结构。
- 更新启动、停止和日志查看脚本，使脚本只读取用户传入的配置并显示实际使用的镜像、容器、端口和日志来源。
- 增加静态配置检查和真实容器验收。检查镜像构建、显式优化依赖构建、指定 GPU 可见性、模型只读挂载、缓存挂载、共享内存、健康/就绪接口、HTTP 接口、流式响应、Prometheus 指标、API Key、CORS、请求 ID 和 SIGTERM 优雅退出。

验收：不同宿主机只通过参数即可完成构建和启动；未传入可选参数时使用通用默认值，未传入必须参数时给出明确错误；容器内 GPU、模型和缓存映射符合启动日志；指定 GPU 不会因 Compose 设备请求冲突而加载其他卡；服务功能与宿主机启动保持一致；所有 Docker 测试命令、环境变量、镜像标签和已知限制记录在对应 PR 文档中。

提交流程：从阶段 10.5.2 合入后的最新 `master` 创建分支，先创建 Draft PR，完成开发、测试、审阅和 Docker 验证后压缩为一个最终功能 commit，再将该 PR 合入 `master`。PR 记录在 `docs/development/pull_requests/` 中保存实际 PR 编号、构建参数、运行参数、GPU 映射、测试结果和限制。

### 阶段 10.6～10.7：在线服务后续能力

阶段 10.6～10.7 已完成并合并为一个独立交付（PR #20），作为进入阶段 11 之前的在线服务基础能力：

- **阶段 10.6：健康、就绪、版本与服务探针**。新增 liveness/readiness、`/version` 和服务信息接口，区分进程存活、模型加载完成和 Engine 可接受请求；Compose 健康检查使用 readiness 探针。
- **阶段 10.7：HTTP 安全、请求标识与超时控制**。增加 API Key、CORS/root path、请求 ID、访问日志控制、请求体限制、HTTP 请求超时和可配置优雅退出。

两个阶段共用一个分支、一个 Draft PR 和一个最终功能 commit。该交付已完成，为 10.5.2 和 10.5.3 的启动参数及 Docker 运行时验收提供服务探针与 HTTP 控制能力。

### 阶段 11：MoE 单卡模型后端

最终 commit：`feat: add mixture of experts model backend`

当前状态：**已完成并合入 master**。阶段分支 `feature/moe-model-backend` 已通过 PR #23 合并，阶段记录见 [PR #23 开发与验收记录](pull_requests/0023-moe-model-backend.md)。

已完成的可独立验证部分：

- 识别 `qwen3_moe` 配置以及专家数、Top-k、中间层尺寸和 shared expert 元数据；
- 支持 Qwen3-MoE fused 和 split 专家权重名称解析，并对已下载分片执行只读元数据检查；
- 实现 FP32 Router softmax、Top-k、权重归一化、局部专家 dispatch/combine；
- 实现可读的 SwiGLU 本地专家计算和可选 shared expert 分支；
- 增加 CPU 单元测试、GPU2 Prefill/Decode 形状测试、GPU2 合成基准，以及与 Transformers Qwen3-MoE 层的数值对照测试；
- 对尚未接入 Paged KV 和统一 Engine 的 MoE 模型建立明确运行时边界错误，避免被误当作已支持能力。

待模型下载完成后执行：

- 对全部 safetensors 分片执行 48 层专家权重覆盖和形状完整性检查；
- 接入 Qwen3-MoE 的完整模型结构、Prefill/Decode、Paged KV、连续 batching 和采样流程；
- 在单卡可承载的 tiny MoE 配置上完成端到端输出、显存、吞吐和专家负载验证；
- 完整 30B BF16 checkpoint 在 CPU 上完成加载和 Native Runtime 单步验证。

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

阶段 11 的目录边界：

```text
mango/
├── models/
│   ├── config.py
│   ├── registry.py
│   └── weight_loader.py
├── compute/
│   ├── model_runner.py
│   ├── runtime.py
│   ├── models/
│   │   ├── qwen3.py
│   │   └── qwen3_moe.py
│   └── layers/
│       └── moe/
│           ├── router.py
│           ├── experts.py
│           ├── block.py
│           └── dispatch.py
├── tests/
│   ├── unit/
│   │   ├── test_moe_router.py
│   │   ├── test_moe_experts.py
│   │   └── test_moe_weights.py
│   ├── correctness/
│   │   └── test_moe_reference.py
│   └── integration/
│       └── test_moe_gpu.py
└── benchmarks/
    └── end_to_end/
        └── moe.py
```

目录职责：

- `mango/models/` 负责模型配置、模型注册、Hugging Face 权重名称映射和完整性检查；
- `mango/compute/models/` 负责 Qwen3 稠密模型和 Qwen3-MoE 的模型结构；
- `mango/compute/layers/moe/` 负责可复用的 Router、Top-k、专家计算、Token dispatch/combine 和专家负载统计；
- `mango/compute/model_runner.py` 和 `mango/compute/runtime.py` 只负责选择模型并接入现有 Engine、Paged KV Cache、连续 batching 和采样流程；
- `tests/` 分离单元、数值正确性和 GPU 端到端测试；
- `benchmarks/end_to_end/moe.py` 记录 Prefill、Decode、显存、吞吐和专家负载。

阶段 11 不复制独立版本目录，也不把 TP、EP、量化 Kernel 或光交换传输实现混入 MoE 模型目录。后续 TP/EP 通过 `mango/distributed/` 和 MoE dispatch 接口接入，量化通过 `mango/quantization/` 接入。

### 阶段 12：TP / PP / DP 多卡执行

状态：**开发完成，PR #24**。性能补充测试已完成，PR #25。

阶段记录：[TP、PP、DP 多卡执行](pull_requests/0024-distributed-execution.md)；[性能补充原始结果](../../benchmarks/reports/pr-0024/README.md)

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

当前进度：单 GPU dense Qwen3 的预量化 FP8 checkpoint 加载、从 BF16 在线 FP8 量化、Triton block-scaled Linear、CUDA Graph 和 `torch.compile` 路径已经实现并完成 RTX 4090 测试，记录见 PR #27。测试显示稳态权重显存约降低 53%，但 FP8 吞吐较 BF16 低约 28%，因此当前结果只证明显存收益，不宣称吞吐提升。阶段 13 仍未完成：NVFP4、FP8 MoE Expert 和 TP/PP/DP 组合仍待实现与验证；FP8 多卡路径在这些限制解除前会明确拒绝启动。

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
| 基础流式生成和服务接口 | 阶段 10 |
| 精简增量流式、终端渲染与发送粒度 | 阶段 10.1 |
| 标准文本接口、messages、thinking 与停止条件 | 阶段 10.2 |
| 服务参数拆分与规范错误响应 | 阶段 10.2 |
| 统一日志、请求诊断与请求触发的在线统计 | 阶段 10.3 |
| Prometheus、延迟分布与真实 HTTP benchmark | 阶段 10.4 |
| 统一启动配置、运行/开发镜像与 Compose | 阶段 10.5 |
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
统一 Engine / CLI / 文本服务接口
  → 请求触发的在线日志、指标与容器启动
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
