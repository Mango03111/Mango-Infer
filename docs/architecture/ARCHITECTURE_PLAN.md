# Mango-Infer 架构与演进规划

本文档描述当前仓库的真实架构，并区分已实现能力与后续目标。代码位置以当前目录为准；PD 分离、真实 KV 传输和光交换仍是未完成方向，不能视为已有功能。

## 项目定位

Mango-Infer 是一个围绕在线大模型推理、Paged KV Cache 管理和数据中心推理扩展开展研究的框架。当前可运行基线是 Qwen3 dense 单卡推理；仓库还包含阶段性的 Qwen3-MoE、TP/PP/DP 和 dense FP8 支持。

当前请求执行链路：

```text
CLI / HTTP API
  → Engine / AsyncEngine
  → EngineCore
  → Scheduler → SchedulePlan
  → Executor → Worker
  → SingleGPURuntime
  → NativeQwen3
  → PagedKVCache / Attention / Sampling
```

## 当前代码结构

```text
mango/
├── entrypoints/       CLI、HTTP 服务、OpenAI 风格协议和流式编码
├── engine/            Engine API、请求协调、Executor、Worker 和输出
├── control/           请求状态、调度策略、执行计划和容量准入
├── compute/           模型加载、Qwen3 前向、Runtime、Attention、融合与采样
│   ├── layers/moe/    MoE 路由、专家执行和 token dispatch
│   └── models/        Qwen3-MoE 模型执行适配
├── kv/                KV 页面、Paged Cache、前缀索引、布局与容量
├── distributed/      torch.distributed 通信及 TP、PP、DP 组件
├── models/            模型配置、注册、tokenizer 与权重加载
├── quantization/      dense fine-grained FP8 加载和 Triton Linear 路径
├── observability/     在线服务统计与 Prometheus 指标
├── transport/         Local KV transport 抽象和本地实现
└── pd/                PD 领域的预留包；当前没有完整 PD 执行器

tests/
├── unit/              CPU 可执行的模块和协议测试
├── integration/       单卡 GPU、服务和分布式集成测试
└── correctness/       参考实现与数值正确性测试

benchmarks/
├── end_to_end/        Engine、KV、执行、服务和量化基准
├── throughput/        在线 HTTP 负载客户端
└── reports/           带 PR 编号的原始结果和复现材料

docs/
├── architecture/      架构说明
├── benchmarks/        基准方法
├── deployment/        Docker 部署
├── development/       Roadmap、工作流和 PR 记录
├── guides/            使用指南
└── assets/logos/      README 与文档图片资源
```

## 已实现的边界

| 模块 | 当前职责 | 边界与限制 |
|---|---|---|
| `entrypoints` | 解析 CLI/配置，提供原生和 OpenAI 风格 HTTP 接口、流式返回 | Chat Completions 工具调用尚未实现 |
| `engine` | 接收生成请求，协调请求生命周期、执行器和结果保留 | 对外接口不应直接管理 CUDA kernel 或物理 KV 页面 |
| `control` | 从 tensor-free snapshot 生成不可变计划，并验证调度决策 | 不持有模型权重、CUDA tensor 或具体算子实现 |
| `compute` | 加载和执行 Qwen3，运行 Prefill/Decode、Attention 和采样 | 当前主路径面向 Qwen3；优化后端需要匹配的软件依赖 |
| `kv` | 管理页面分配、引用、前缀命中、回收和容量策略 | 前缀复用限于本地 Runtime；不是跨进程 KV 传输 |
| `distributed` | 通过 PyTorch distributed 提供 TP、PP、DP 的阶段性执行能力 | 稠密 Qwen3 的 TP/PP 本地权重与 KV 分片已验证。在线 DP 在本机通过独立进程提供副本路由，四卡 NCCL 组合仍待验证 |
| `quantization` | dense Qwen3 fine-grained FP8 checkpoint 与在线量化执行 | 单 GPU；吞吐低于 BF16；MoE FP8 和多卡 FP8 不支持；NVFP4 暂缓 |
| `transport` | 定义本地传输操作接口并提供进程内实现 | 当前不搬运 GPU KV 张量，不提供 GPU P2P、NCCL KV transport 或 RDMA |
| `pd` | 为后续 PD 领域保留包边界 | 尚无 Prefill/Decode worker 分离与协调状态机 |
| `observability` | 汇总请求指标、服务吞吐和 Prometheus 导出 | 不应在逐 token 热路径引入阻塞同步 |

## 依赖方向

```text
entrypoints → engine → control → executor / worker → compute
                                   │                    ├── kv
                                   │                    ├── distributed
                                   │                    └── quantization
                                   └── observability

transport → KV 数据传输抽象
pd        → 未来协调 Prefill、传输与 Decode；当前未接入执行链路
```

控制面通过计划描述要运行的工作，Runtime 持有设备执行和 KV 生命周期。KV 元数据管理与 KV 数据传输保持分离，避免 Scheduler 与特定通信后端耦合。

## 后续目标架构

PD 分离之前，优先补足已有单卡、多卡、服务和量化功能的正确性与性能，不为未来硬件提前增加无实际使用者的抽象。PD 阶段再逐步形成：

```text
Prefill worker
  → KV block manifest / transfer request
  → transport backend
  → Decode worker
```

未来传输后端按验证顺序演进：

```text
Local simulation → GPU P2P / NCCL → RDMA → optical-switch adapter
```

这些属于目标设计，并非当前实现。每个传输后端需要明确异步完成、取消、错误、版本/校验及带宽时延模型，并通过端到端结果一致性验证。

## 演进原则

1. 以当前可运行代码为基线，文档和能力声明不得超出实际测试范围。
2. 先建立可复现正确性与性能基线，再决定是否保留优化。
3. 保持控制面、设备执行、KV 生命周期和数据传输接口的职责边界。
4. GPU、模型、CUDA/PyTorch 和依赖版本作为实验参数记录，不固化单机配置。
5. 新硬件和并行组合必须有实机测试；模拟结果不作为硬件性能结论。
6. 每个功能阶段通过独立分支和 PR 交付，并将阶段改动整理成单一最终 commit。

## 分阶段演进

下表仅概述方向；未标记为完成的项目都不是当前可用能力。当前缺口和优先次序见[开发路线图](../development/ROADMAP.md)。

| 阶段 | 内容 | 状态 |
|---|---|---|
| 已完成基线 | 单卡 Qwen3、调度、Paged KV、服务、MoE、多卡基础和 dense FP8 | 已有实现；能力缺口见 Roadmap 和 PR 记录 |
| PD 前完善 | A100/MoE 验证、工具调用、多卡分片与 DP 服务路由、FP8 profiling 与优化、文档和接口问题 | 进行中，按开放 Issue 拆分 |
| PD 执行 | Prefill/Decode worker、请求协调、传输队列和 KV manifest | 未实现 |
| KV 传输 | GPU P2P/NCCL、异步生命周期、传输/计算重叠、错误恢复 | 未实现 |
| 网络感知调度 | 带宽/时延/拓扑建模和网络选择接口 | 未实现 |
| 光交换适配 | 独立控制器适配与模拟/实机验证 | 未实现 |

## Benchmark 与验收

性能报告应至少记录：

- 源码 commit、模型和 checkpoint 类型；
- GPU 型号、设备拓扑、驱动、CUDA、PyTorch 和关键依赖版本；
- dtype/量化、并行方式和所有启动参数；
- 输入长度、输出长度、batch/concurrency、warmup 和重复次数；
- TTFT、TPOT、端到端延迟、请求/Token 吞吐和显存；
- 输出 token 一致性或数值误差，以及 KV/请求终态资源状态。

分别报告首次加载/编译和 warmed steady-state。单算子结果不能替代端到端服务评估；单卡或模拟结果不能代表多卡、RDMA 或光交换硬件表现。具体测试入口见 [benchmark 指南](../benchmarks/end-to-end.md) 和 PR 编号记录。
