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
