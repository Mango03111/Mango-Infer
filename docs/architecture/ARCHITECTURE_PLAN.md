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
├── compute/           Runtime、Transformers 对照、Attention、融合与采样
│   └── layers/moe/    MoE 路由、专家执行和 token dispatch
├── kv/                KV 页面、Paged Cache、前缀索引、布局与容量
├── distributed/      torch.distributed 通信及 TP、PP、DP 组件
├── models/            模型配置、注册、tokenizer 与执行接口
│   ├── loaders/       通用 Safetensors 表头和切片读取
│   └── architectures/qwen3/  稠密与 MoE 前向、权重验证和分片规则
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
| `compute` | 通过接口调度模型 Prefill/Decode，管理图回放、采样与 KV | 模型前向与分片由适配器提供，优化后端需要匹配的软件依赖 |
| `models` | 解析 checkpoint 和文本配置，匹配原生架构，提供 tokenizer 与权重工具 | 原生注册项为稠密 Qwen3 和 Qwen3-MoE。Worker 与在线 DP 在启动时调用统一部署校验 |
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

## 模型扩展目标架构

启动顺序为 `Checkpoint → ModelConfig → ModelRegistry → 部署校验 → 加载权重 → Runtime`。配置保留 checkpoint 顶层元数据和内部 `text_config`。注册表依据 `architectures` 和对应的 `model_type` 匹配。旧配置缺少 `architectures` 时可以使用明确注册的类型。`engine/model_launch.py` 供 Worker 与在线 DP 共用，在加载权重和启动副本前校验架构、量化与部署配置。注册表按需加载适配器。Worker 在启动时解析适配器，并将它交给 ModelRunner 和 Runtime。

```text
mango/
├── models/
│   ├── config.py、registry.py、tokenizer.py
│   ├── interfaces.py                # 模型执行与支持能力的接口
│   ├── loaders/                     # Safetensors 索引、张量与切片读取
│   └── architectures/
│       ├── qwen3/                   # 稠密/MoE 前向，权重映射与分片规则
│       └── qwen3_5/                 # Qwen3.5 纯文本混合层、权重映射与状态规格
├── compute/
│   ├── model_runner.py              # 模型加载与 Transformers 对照
│   ├── runtime.py                   # 批次、采样与设备执行
│   └── layers/
│       └── gated_delta.py           # Triton 和 PyTorch 递归后端
├── kv/
│   ├── paged_cache.py、kv_layout.py
│   ├── recurrent_state.py           # 每请求卷积、递归状态和槽位池
│   └── hybrid_prefix.py             # 联合持有 KV 页与递归快照，命中、恢复和逐出
├── distributed/                     # 进程组、通信和并行原语
└── quantization/                    # 量化格式与算子
```

`interfaces.py` 定义 `ModelAdapter` 与 `NativeModel`。Qwen3 适配器负责 checkpoint 验证、模型模块路径、并行切分与融合映射。通用 Safetensors 读取器负责打开分片、查找键名、核对形状和读取切片。Runtime 按执行对象给出的 rank 本地布局分配 Paged KV，再通过同一个对象调用前向、logits 和可编译的 Prefill。图回放的批量边界也由执行对象提供。Transformers 对照路径可以加载未进入原生注册表的 checkpoint，用于接入新架构时对比数值。

全注意力模型沿用 Paged KV。Qwen3.5 适配器通过 `RecurrentModel` 提供混合层前向与状态规格。Runtime 只给全注意力层分配 KV 页，为每个活跃请求另分配一个状态槽保存 Gated DeltaNet 的卷积与 FP32 递归状态。状态池按并发上限预分配，运行时确认 KV 预算前会计入这部分显存。请求完成、取消、失败或被抢占时释放槽位。新请求拿到槽位后清零，命中快照时直接覆盖两类状态。

混合模型的 CUDA Graph 只捕获单步 Decode。Graph 持有固定地址的 KV 元数据和 GPU 状态槽索引，捕获使用调度器不可分配的临时 KV 页和状态槽，回放前切换到真实请求索引。编译 Prefill 由模型适配器提供独立入口。卷积和变长 Gated DeltaNet 递归使用显式标注状态写入的自定义算子，批次边界在编译区外准备。组合模式继续由 MangoInfer 自己管理 Decode 图。

混合前缀缓存只索引页对齐的完整快照，每项联合持有自身计算时使用的 KV 页、卷积历史和 FP32 递归状态。在相同设备流上保存和恢复状态。调度器只读取 CPU 页引用、命中长度、对齐位置和并发上限。KV 按 `reserved` 预留或按 `dynamic` 增长，递归请求槽位数固定为并发上限。抢占时同时释放两类活跃资源，重新排队后从仍有效的快照或零状态重放已有 token。稠密模型继续使用独立的 `PrefixCache`。

上述目录按阶段落地。每步都要对现有模型做实机 A/B 测试，并在修复可复现的性能退化后提交验收。阶段范围和依赖见 [Roadmap 第四阶段](../development/ROADMAP.md#第四阶段模型架构扩展与执行解耦)。

## PD 分离与传输目标架构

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
| 模型架构扩展 | 注册与部署校验、Qwen3 适配器、第二个全注意力模型、混合状态与缓存生命周期 | 按 Roadmap 第四阶段推进 |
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
