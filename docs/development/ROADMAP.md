# Mango-Infer 开发路线与进度

本文档是当前阶段的执行计划。目标是先完成一个可运行、可测试、可复现的单卡推理闭环，将高性能计算路径与 Engine 控制路径整合起来。阶段 1 直接在 `master` 上完成并提交；后续功能阶段按照独立分支和 PR 推进。

## 当前目标

完成以下单卡运行链路：

```text
CLI
  → Engine
  → EngineCore
  → Scheduler
  → Executor
  → Worker
  → ModelRunner
  → Paged KV Cache
  → Decode
  → Token 输出
```

当前范围包括：

- Qwen3-0.6B 单卡推理；
- tokenizer 和对话模板；
- Prefill 与 Decode；
- Paged KV Cache；
- 连续 batching；
- Attention 优化后端；
- CUDA Graph；
- `torch.compile`；
- Engine、EngineCore、Executor、Worker 分层；
- 单卡 `tp=1` 执行路径；
- 可重复的正确性和性能测试。

当前暂缓：

- Prefill/Decode 跨设备拆分；
- NCCL、RDMA 和跨节点 KV 传输；
- 光交换设备和网络控制器；
- MoE、专家并行和低精度量化；
- 完整 OpenAI 服务协议；
- 多节点部署。

## 分支和 PR 流程

阶段 1 直接在 `master` 上完成并提交，不创建分支和 PR。后续每个功能阶段单独创建分支，阶段内部保留多个功能 commit，完成后创建 PR；检查通过后使用 merge commit 合入 `master`，不使用 squash。

```text
master
  └── 阶段分支
        └── 多个功能 commit
              └── PR
                    └── merge commit → master
```

后续功能阶段开始前执行：

```bash
git checkout master
git pull origin master
git checkout -b <branch-name>
```

每个 commit 前执行：

```bash
PYTHONPATH=. python -m pytest
PYTHONPATH=. python -m compileall -q mango tests
git diff --check
```

涉及 GPU 的阶段还必须执行单卡 smoke test、输出正确性检查和性能 benchmark。

## 阶段计划

### 阶段 0：仓库基础和接口

分支：已完成

状态：**已完成**

已完成内容：

- Python 包和基础工程配置；
- Engine、Request、Scheduler；
- KVBlock、KVManager、KVLayout；
- KVTransport、LocalKVTransport；
- Phase 0 单元测试和架构文档；
- 9 个单元测试全部通过。

### 阶段 1：仓库术语清理

分支：`master`（直接提交）

PR：不创建 PR

计划 commit：

1. `docs: normalize repository architecture terminology`

工作内容：

- 清理架构文档中的外部来源描述；
- 将版本化描述改为功能和接口描述；
- 检查 README、代码注释、docstring、脚本和配置；
- 确保当前仓库文件只描述 Mango-Infer 自身的功能和架构。

验收条件：

- 仓库文本中没有外部项目名称、版本标签或来源说明；
- 文档链接有效；
- 测试、编译和格式检查通过。

状态：**已完成**

### 阶段 2：单卡模型运行时

分支：`feature/single-gpu-runtime`

PR：[#1 — feat: add single GPU inference runtime](https://github.com/Mango03111/Mango-Infer/pull/1)

计划 commit：

1. `feat: add model configuration and tokenizer loading`
2. `feat: implement dense model runner`
3. `feat: add paged KV cache and continuous batching`
4. `feat: add optimized attention and graph execution`

工作内容：

- 加载模型配置、权重和 tokenizer；
- 实现对话模板处理；
- 实现 Qwen3-0.6B 的 ModelRunner；
- 实现 Prefill、Decode 和采样；
- 将逻辑 KV block 连接到实际 GPU 存储；
- 实现连续 batching；
- 接入 Attention 优化、CUDA Graph 和 `torch.compile`。

验收条件：

- 单卡可以生成有效文本；
- 对话模板生效；
- KV Cache 正确复用；
- eager 和优化路径输出满足正确性要求；
- 记录 TTFT、TPOT、端到端延迟和吞吐。

开发状态：**实现与验收通过**。基础组件见 [PR #1](https://github.com/Mango03111/Mango-Infer/pull/1)，执行闭环补齐见 [PR #2](https://github.com/Mango03111/Mango-Infer/pull/2)。合入状态以对应 PR 为准。

补充分支：`feature/runtime-execution`。先创建 Draft PR 取得编号，再开发、测试和记录 benchmark，最终整理为一个功能 commit：`feat: complete single GPU runtime execution`。

已完成：

- [x] 显式 Qwen3 前向、Prefill/Decode、采样及加载完整性校验；
- [x] 实际 paged KV pool、增量扩容、跨页访问与回收；
- [x] 连续 batching、分块 Prefill、动态加入和当前步 token budget；
- [x] 分页 Attention、快速算子、Prefill 编译、Decode CUDA Graph 和异步执行；
- [x] 单元测试、真实模型 GPU 正确性验证和 28 组 benchmark；
- [x] 编号 PR 文档、原始实验数据、启动命令和限制说明。

详细特性和性能对比见 [PR #2 记录](pull_requests/0002-runtime-execution.md)。

### 阶段 3：Engine 控制与 Worker 执行

分支：`feature/engine-control-plane`

PR：[#3 — feat: add engine control and worker execution](https://github.com/Mango03111/Mango-Infer/pull/3)

计划 commit：

1. `feat: add engine core executor and worker`
2. `feat: add single GPU device execution path`
3. `feat: add scheduler worker lifecycle and metrics`

工作内容：

- 建立 EngineCore、Executor、Worker 分层；
- 将 Scheduler 连接到实际执行循环；
- 建立单卡设备执行路径；
- 统一请求生命周期、错误处理和指标采集；
- 保持模型执行和控制面接口解耦。

验收条件：

- Engine 可以驱动真实模型请求；
- Worker 可以执行 Prefill 和 Decode；
- 请求状态和输出生命周期完整；
- 单卡 `tp=1` 路径测试通过。

状态：**已完成并合入 master**

已完成：

- [x] EngineCore、Executor、SingleGPUWorker 分层；
- [x] Scheduler 到单卡运行时的真实执行闭环；
- [x] 请求提交、Prefill、Decode、完成、取消和失败状态处理；
- [x] 控制面和运行时指标；
- [x] CPU 单元测试和物理 GPU 2 上的 Qwen3-0.6B smoke test。

详细实现和验证见 [阶段 3 PR 记录](pull_requests/0003-engine-control-plane.md)。

### 阶段 4：运行时与控制面集成

分支：`feature/runtime-integration`

PR：`feat: integrate inference runtime and execution layers`

计划 commit：

1. `feat: integrate runtime and control plane`
2. `feat: add unified inference CLI and benchmark`
3. `test: add end to end inference correctness tests`

工作内容：

- 打通 CLI、Engine、Scheduler、Executor、Worker 和 ModelRunner；
- 提供统一模型运行命令；
- 添加单请求、连续请求和连续 batching benchmark；
- 对比不同执行模式的性能；
- 整理启动方式、配置和实验记录。

验收条件：

- 可以通过统一 CLI 运行 Qwen3-0.6B；
- 单请求和连续请求均能正确输出；
- benchmark 可重复执行；
- 文档记录硬件、配置、版本和性能数据。

状态：**已完成并合入 master**

已完成：

- [x] Engine、EngineCore、Scheduler、Worker 和单卡运行时统一入口；
- [x] 统一 CLI，支持本地模型、chat template、JSON 输出和运行参数；
- [x] 单请求、连续请求和端到端 benchmark；
- [x] CPU、GPU 正确性测试和 CLI smoke test。

详细实现和验证见 [阶段 4 PR 记录](pull_requests/0005-runtime-integration.md)。

## 进度记录

| 阶段 | 分支 | PR | 状态 | 完成日期 | 备注 |
|---|---|---|---|---|---|
| 阶段 0 | 已完成 | 已合入 | 已完成 | 2026-11-07 | 基础接口和测试完成 |
| 阶段 1 | `master` | 不创建 | 已完成 | 2026-11-08 | 术语清理直接提交 |
| 阶段 2 | `feature/single-gpu-runtime` / `feature/runtime-execution` | [#1](https://github.com/Mango03111/Mango-Infer/pull/1)、[#2](https://github.com/Mango03111/Mango-Infer/pull/2) | 实现与验收通过 | 2026-11-08 | 执行闭环完成；28 组 benchmark，原始数据与编号文档已记录 |
| 阶段 3 | `feature/engine-control-plane` | [#3](https://github.com/Mango03111/Mango-Infer/pull/3) | 已完成并合入 master | 2026-11-09 | Engine、Worker 和单卡执行闭环；merge commit `43a57a4` |
| 阶段 4 | `feature/runtime-integration` | [#5](https://github.com/Mango03111/Mango-Infer/pull/5) | 已完成并合入 master | 2026-11-10 | 统一 Engine、CLI、benchmark 和端到端测试 |

每次完成一个 commit、PR 或阶段后，更新对应的状态、commit 哈希、PR 地址、验证结果和性能数据。

## 完成标准

当前目标完成时，Mango-Infer 应满足：

```text
单卡 Qwen3-0.6B
  → 统一 CLI 启动
  → 正确执行 Prefill / Decode
  → 实际使用 Paged KV Cache
  → 支持连续 batching
  → 支持优化执行路径
  → 有可重复 benchmark
  → 有完整测试和运行文档
```

## 阶段 2 验证记录

阶段 2 的四个计划 commit 已完成。验证结果：

- Python 单元测试：`22 passed, 1 skipped`；
- `compileall`：通过；
- `git diff --check`：通过；
- 物理 GPU 2：成功加载 Qwen3-0.6B；
- chat template：生成 prompt token 数 16；
- 单卡生成：成功生成 8 个 token；
- CUDA attention：输出形状 `[1, 4, 2, 16]`，设备为 `cuda:0`（映射到物理 GPU 2）。

### 提交与 PR

- `3ed0c7e`：模型配置与 tokenizer；
- `ca71428`：dense ModelRunner；
- `16e11a3`：paged KV 存储和连续 batching 队列；
- `6acd749`：Attention 后端、编译和 CUDA Graph 辅助组件；
- [PR #1](https://github.com/Mango03111/Mango-Infer/pull/1)：目标分支为 `master`，合并方式为 merge commit，保留功能提交。

### 基础组件合入时的验收缺口与补齐

PR #1 合入时，ModelRunner 仍使用 Transformers 的缓存和生成路径，独立组件未接入模型执行循环。此前的 CUDA attention smoke test 只验证组件。

PR #2 现已补齐：

- [x] 原生模型执行循环实际使用 paged KV pool 和连续 batching；
- [x] 模型 eager、编译、CUDA Graph 和异步路径的输出一致性验证；
- [x] TTFT、TPOT、端到端延迟、吞吐和显存测量。

验证采用 CPU 单元测试和显式启用的 GPU 集成测试，性能矩阵包含 28 组配置、84 次正式测量。所有正式测量的输出 token 哈希均与相同输入的对照一致。完整指标、预热成本、环境、限制及运行方式均记录在 [PR #2 文档](pull_requests/0002-runtime-execution.md) 和 [PR 索引](pull_requests/README.md)。

阶段 4 已完成；当前单卡统一运行链路、CLI、benchmark 和端到端测试均已合入 master。后续可在此基础上规划多卡执行、跨设备 KV 传输或服务化接口。

## 后续扩展计划（调整版）

阶段 0～4 已完成并合入 `master`。后续计划按照“先稳定单卡基础，再实现 MoE，再扩展多卡和量化，最后实现 PD 分离与 KV 传输调度”的顺序推进。

每个后续阶段都遵循相同流程：

1. 从最新 `master` 创建独立分支；
2. 创建 Draft PR；
3. 在分支内开发并运行阶段测试；
4. 将阶段实现整理为一个最终功能 commit；
5. 更新 `docs/development/pull_requests/` 中的编号记录、启动方式和 benchmark；
6. 转为 Ready，使用 merge commit 合入 `master`。

### 阶段 5：单卡请求生命周期稳定化

分支：`feature/runtime-correctness`

最终 commit：`fix: stabilize single GPU request lifecycle`

内容：

- 修复 Worker 重复上报已完成请求；
- 修复完成、失败、取消和 EOS 的重复计数；
- 清理 Runtime、Worker 和 EngineCore 中的已完成请求；
- 验证 KV 页面在所有终态下正确释放；
- 修正统一 benchmark 的执行模式映射和计时边界；
- 增加长时间连续请求、异常请求和取消请求测试。

验收：连续完成 100 个请求后，完成数为 100，未完成请求为 0，KV 空闲页面恢复初始值。

### 阶段 6：调度计划与设备执行解耦

分支：`feature/scheduler-planning`

最终 commit：`refactor: separate scheduling plans from device execution`

内容：

- 从 Runtime 中抽出 Scheduler 的准入和批次计划；
- 引入 `SchedulePlan`，描述 Prefill、Decode、token budget、请求优先级和页面需求；
- Executor 只接收计划并调用 Worker；
- Worker 只负责模型执行、采样和执行结果；
- 支持混合 Prefill/Decode、动态请求加入和取消；
- 保持单卡 `tp=1` 输出与当前版本一致。

本阶段只做本机调度职责解耦，不实现 PD 分离、远程 KV 传输或网络感知 KV 调度。

### 阶段 7：MoE 单卡模型后端

分支：`feature/moe-model-backend`

最终 commit：`feat: add mixture of experts model backend`

内容：

- MoE 配置、权重映射和完整性检查；
- Router、Top-k 专家选择和 shared expert；
- 本地专家计算、token dispatch/combine；
- 将 MoE 接入统一 Engine、Paged KV Cache、连续 batching 和采样接口；
- 明确动态专家路由与 CUDA Graph、compile 的兼容限制；
- 保留稠密 Qwen3 和 MoE 的公共请求接口。

验收：单卡 MoE 模型可以完成 Prefill/Decode，Router 和专家输出有单元测试，端到端输出与参考实现满足误差阈值。

这一阶段优先于多卡、PD 分离和 KV 传输调度，是后续扩展专家并行的模型基础。

### 阶段 8：GPU 执行路径优化

分支：`feature/gpu-execution-optimization`

最终 commit：`perf: optimize GPU execution and metadata updates`

内容：

- 预分配 batch、slot mapping、block table 和 sequence length 缓冲区；
- 减少每步 Python 列表到 GPU tensor 的构造；
- 将稳定 Decode 元数据更新移动到 GPU；
- 增加 Q/K Norm + RoPE、residual + RMSNorm 等融合路径；
- 优化 QKV、gate/up 权重布局；
- 完善 CUDA Graph 批次桶、padding 和异步 token 回传；
- 统一 eager、FlashAttention、compile 和 Graph 的输入协议。

验收：输出哈希一致，记录 TTFT、TPOT、端到端延迟、吞吐、显存和首次 Graph capture 开销。

### 阶段 9：采样与流式输出

分支：`feature/streaming-sampling`

最终 commit：`feat: add sampling and streaming generation`

内容：

- 统一 `SamplingParams`；
- 支持 greedy、temperature、top-k、top-p、min-p、ignore-eos 和 max tokens；
- 增加 `generate_stream()` 和逐 token 输出；
- 支持异步提交、取消和终态通知；
- 尽可能将采样保留在 GPU，避免不必要的同步；
- 增加离线 API 和服务适配层的共同输出协议。

验收：流式输出与批量输出 token 一致，混合采样参数请求互不影响，取消可以回收 KV 页面。

### 阶段 10：本地前缀缓存与 KV 容量管理

分支：`feature/local-prefix-cache`

最终 commit：`feat: add local prefix cache and KV capacity management`

内容：

- 实现 `none`、`hash` 和 `radix` 本地前缀缓存；
- 支持完整 block 前缀命中、引用计数和冷页面回收；
- 根据权重、Graph 和显存比例估算 KV 容量；
- 增加页面水位、prefix hit、saved prefill tokens 和 eviction 指标；
- 对 KV 不足提供明确的排队、拒绝和错误结果；
- 保证共享前缀的释放和失效安全。

本阶段只做单机本地 KV 存储和前缀复用，不做 PD 分离和跨设备 KV 传输。

### 阶段 11：TP/PP/DP 多卡执行

分支：`feature/distributed-execution`

最终 commit：`feat: add tensor pipeline and data parallel execution`

内容：

- TP：列并行、行并行、词表并行、Attention head 切分和 NCCL 集合通信；
- PP：模型层切分、hidden/residual 通信和不均匀 stage；
- DP：多 Engine 副本、请求分发和聚合指标；
- 单卡 `tp=1, pp=1, dp=1` 与多卡使用统一 Engine 接口；
- 增加进程生命周期、通信异常和资源回收。

验收：TP、PP 的数值正确性，DP 请求隔离和吞吐测试，GPU 不足时提供通信语义测试。

### 阶段 12：量化模型后端

分支：`feature/quantized-model-backend`

最终 commit：`feat: add quantized linear execution backends`

内容：

- FP8 权重和激活缩放；
- NVFP4 block scale；
- 量化 Linear 自动替换；
- 权重检查、误差统计和显存测量；
- 验证量化与 TP、CUDA Graph、compile 的组合约束；
- 对比加载峰值显存、稳态显存、吞吐和输出误差。

验收：Linear 层、logits 和端到端输出均有误差阈值；小 batch 启动成本单独记录。

### 阶段 13：PD 分离与 KV 传输调度（最后阶段）

分支：`feature/pd-kv-transport`

最终 commit：`feat: add prefill decode KV transport scheduling`

内容：

- 将 Prefill Worker 与 Decode Worker 分离；
- 将 KVTransport 从元数据状态机扩展为实际 KV 张量传输；
- 支持本机 GPU P2P、NCCL、pinned CPU staging 和可控模拟网络；
- 增加传输队列、优先级、带宽、时延、deadline 和取消；
- Scheduler 根据 KV 传输状态安排 Decode；
- 支持计算与 KV 传输重叠；
- 增加 block 版本、序列号、校验和、重试和失败恢复；
- 为光交换网络控制器保留独立适配接口；
- 使用模拟器完成没有光交换硬件时的可重复调度测试。

状态机：

```text
KV_READY
  → TRANSFER_QUEUED
  → TRANSFERRING
  → TRANSFERRED
  → DECODE_READY
  → DECODING
```

验收：本地模拟传输、P2P/NCCL 传输和直接本地执行输出一致；传输中的取消、超时和失败不泄漏页面；带宽和时延会改变调度顺序；GPU 计算与传输可以重叠。

这是整个后续计划的最后阶段，PD 分离、跨设备 KV Cache 和网络感知 KV 调度在此之前不进入正式实现。

### 调整后的执行顺序

```text
阶段 5：生命周期稳定化
  → 阶段 6：调度计划解耦
  → 阶段 7：MoE 单卡后端
  → 阶段 8：GPU 执行优化
  → 阶段 9：采样与流式输出
  → 阶段 10：本地前缀缓存与容量管理
  → 阶段 11：TP / PP / DP
  → 阶段 12：量化后端
  → 阶段 13：PD 分离与 KV 传输调度
```

阶段 5～12 完成后，Mango-Infer 具备稳定的单卡运行时、MoE 后端、多卡执行和量化基础；阶段 13 再在这些稳定能力之上实现 PD 分离和网络感知 KV 调度。
