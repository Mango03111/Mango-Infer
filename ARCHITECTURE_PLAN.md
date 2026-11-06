# Mango-Infer 仓库与架构规划

## 1. 项目定位

Mango-Infer 是面向数据中心大模型推理的研究型框架，目标是在高吞吐推理基础上，统一支持：

- Prefill/Decode（PD）分离；
- GPU、CPU、RDMA 和光交换网络之间的 KV Cache 传输；
- KV Cache 感知的请求调度与传输调度；
- TP、PP、DP、EP 等计算并行；
- FlashAttention、FlashInfer、CUDA Graph、torch.compile 和量化后端；
- 可复现实验、链路模拟和真实硬件测量。

仓库采用单一主线架构。`dzyy-vllm` 的 V0～V6 作为参考和验证来源，Mango-Infer 不继续复制多个冻结版本目录，而是通过稳定接口逐步演进。

## 2. 设计原则

### 2.1 控制面与计算面分离

请求生命周期、调度、KV 账本和传输策略属于控制面；模型前向、Attention、采样和 KV GPU 张量属于计算面。控制面不直接依赖具体 CUDA kernel。

### 2.2 KV 管理与 KV 传输分离

`KVManager` 负责逻辑块、物理块、前缀命中和生命周期；`KVTransport` 负责数据搬运；调度器只提交传输意图，不绑定 NCCL、RDMA 或光交换实现。

### 2.3 传输后端可替换

传输接口从本机内存复制开始，逐步扩展到 CUDA IPC、GPU P2P、NCCL、RDMA 和 Optical Circuit Switching（OCS）。每个后端应共享统一的异步事件、带宽、时延和错误模型。

### 2.4 先正确性，再性能，再硬件特化

先用单卡和 CPU/PyTorch 参考路径验证 token、KV 和调度正确性，再接入 Triton/FlashInfer/CUDA Graph，最后加入 RDMA 和真实光交换设备。

### 2.5 可观测和可复现

所有 benchmark 记录模型、硬件、拓扑、版本、配置、请求负载、缓存命中、传输时延和吞吐。性能报告与原始 JSON 数据一起保存。

## 3. 推荐仓库结构

```text
Mango-Infer/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── Makefile
├── .gitignore
├── .pre-commit-config.yaml
│
├── mango/
│   ├── __init__.py
│   ├── entrypoints/
│   │   ├── cli.py
│   │   ├── api_server.py
│   │   └── openai/
│   │       ├── api_server.py
│   │       └── protocol.py
│   ├── engine/
│   │   ├── engine.py
│   │   ├── async_engine.py
│   │   ├── engine_args.py
│   │   └── output.py
│   ├── control/
│   │   ├── client.py
│   │   ├── engine_core.py
│   │   ├── executor.py
│   │   ├── worker.py
│   │   ├── scheduler.py
│   │   └── request.py
│   ├── compute/
│   │   ├── model_runner.py
│   │   ├── batch.py
│   │   ├── sampler.py
│   │   ├── cuda_graph.py
│   │   ├── layers/
│   │   ├── attention/
│   │   └── models/
│   │       ├── qwen3.py
│   │       └── loader.py
│   ├── kv/
│   │   ├── block.py
│   │   ├── block_manager.py
│   │   ├── cache_manager.py
│   │   ├── prefix_cache.py
│   │   ├── kv_layout.py
│   │   └── metadata.py
│   ├── pd/
│   │   ├── coordinator.py
│   │   ├── prefill_worker.py
│   │   ├── decode_worker.py
│   │   ├── request_state.py
│   │   └── policy.py
│   ├── transport/
│   │   ├── base.py
│   │   ├── local.py
│   │   ├── cuda_ipc.py
│   │   ├── nccl.py
│   │   ├── rdma.py
│   │   └── optical_switch.py
│   ├── network/
│   │   ├── topology.py
│   │   ├── link.py
│   │   ├── port.py
│   │   ├── circuit.py
│   │   └── controller.py
│   ├── distributed/
│   │   ├── parallel_state.py
│   │   ├── tp.py
│   │   ├── pp.py
│   │   ├── dp.py
│   │   ├── ep.py
│   │   └── communication.py
│   ├── models/
│   │   ├── registry.py
│   │   ├── config.py
│   │   └── weight_loader.py
│   ├── quantization/
│   │   ├── base.py
│   │   ├── fp8.py
│   │   └── nvfp4.py
│   ├── observability/
│   │   ├── metrics.py
│   │   ├── tracing.py
│   │   └── profiling.py
│   └── utils/
│       ├── device.py
│       ├── config.py
│       ├── memory.py
│       └── logging.py
│
├── csrc/
│   ├── kv_transport/
│   ├── optical_switch/
│   └── kernels/
├── configs/
│   ├── models/
│   ├── hardware/
│   ├── topology/
│   └── experiments/
├── benchmarks/
│   ├── end_to_end/
│   ├── prefill_decode/
│   ├── kv_transfer/
│   ├── optical_switch/
│   ├── throughput/
│   └── reports/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── correctness/
│   ├── distributed/
│   ├── pd/
│   ├── kv/
│   ├── transport/
│   └── e2e/
├── examples/
│   ├── offline/
│   ├── serving/
│   ├── pd_disaggregation/
│   └── optical_switch/
├── docs/
│   ├── architecture/
│   ├── design/
│   ├── pd_disaggregation/
│   ├── kv_cache/
│   ├── optical_network/
│   ├── performance/
│   ├── development/
│   └── references/
├── scripts/
│   ├── setup_env.sh
│   ├── run_single_gpu.sh
│   ├── run_pd_demo.sh
│   ├── run_kv_transfer.sh
│   └── profile.sh
└── docker/
    ├── Dockerfile
    ├── Dockerfile.dev
    └── compose.yaml
```

## 4. 模块边界

| 模块 | 职责 |
|---|---|
| `engine` | 对外推理 API、请求生命周期和流式输出 |
| `control` | EngineCore、Scheduler、Executor、Worker 控制链路 |
| `compute` | 模型前向、Attention、采样、CUDA Graph 和编译 |
| `kv` | KV block、页面、前缀缓存、位置和生命周期 |
| `pd` | Prefill/Decode 分离、请求状态和 PD 调度策略 |
| `transport` | KV 数据传输抽象及 Local/CUDA IPC/NCCL/RDMA/OCS 后端 |
| `network` | 节点、GPU、NIC、链路、光路和拓扑状态 |
| `distributed` | TP、PP、DP、EP 和通信组 |
| `models` | 模型注册、配置解析和权重加载 |
| `quantization` | FP8、NVFP4 等可插拔低精度执行 |
| `observability` | 指标、trace、profiling 和实验记录 |

关键依赖方向：

```text
entrypoints → engine → control → compute
                         ├── kv
                         ├── pd
                         ├── transport → network
                         └── distributed
models / quantization → compute
observability ← 各层事件和指标
```

`kv` 不直接依赖 `optical_switch`；`transport` 通过接口访问 `network`；`pd` 只产生调度计划和传输请求。

## 5. V4/V5/V6 复用策略

### 5.1 V4 作为系统底座

吸收 V4 的：

- Engine / Client / EngineCore / Executor / Worker 分层；
- TP、PP、DP 的设备和通信抽象；
- 多进程控制面；
- driver 侧 KV 账本与 compute 侧 GPU KV pool 分离。

不直接继承 V4 的具体文件布局，而是将并行和执行接口重组为 Mango-Infer 的稳定 API。

### 5.2 V3 作为单卡执行基线

吸收 V3 的：

- Paged KV Cache；
- Continuous Batching；
- FlashAttention/FlashInfer；
- CUDA Graph；
- torch.compile；
- ZOS 的异步执行思想。

V3 的单卡 dense Qwen3 路径作为第一阶段 correctness 和性能基线。

### 5.3 V5 作为后续 MoE 插件

吸收 V5 的：

- Router 和 Top-k expert 选择；
- Expert dispatch/combine；
- 专家权重加载；
- Expert Parallel（EP）。

EP 不应侵入 `pd` 和 `transport` 的基础接口，后续通过 `distributed/ep.py` 接入。

### 5.4 V6 作为量化插件

吸收 V6 的：

- FP8 Linear；
- NVFP4 Linear；
- 量化权重转换和质量评估。

量化只替换计算后端，不改变请求、KV 和传输协议。

## 6. PD 与 KV Cache 设计

建议的核心对象：

```text
KVBlock
  block_id
  token_range
  owner
  location
  state
  version
  checksum

KVTransferRequest
  request_id
  block_ids
  source
  destination
  bytes
  priority
  deadline
  status

PDRequestState
  prompt_state
  prefill_state
  transfer_state
  decode_state
```

状态流转：

```text
WAITING
  → PREFILLING
  → KV_READY
  → TRANSFERRING
  → DECODE_READY
  → DECODING
  → FINISHED
```

调度职责：

```text
Scheduler：决定请求和 token 何时执行
KVManager：决定哪些 KV block 可用
PDCoordinator：协调 Prefill 与 Decode
KVTransport：执行 KV block 搬运
OpticalSwitchController：选择或配置光路
```

## 7. 传输后端演进

```text
LocalKVTransport
    → CUDA IPC / GPU P2P
    → NCCL
    → RDMA
    → OpticalSwitchTransport
```

每个后端统一实现：

- `submit()`：提交异步传输；
- `poll()`：查询状态；
- `wait()`：等待完成；
- `cancel()`：取消未开始传输；
- `estimate()`：估计时延、带宽和占用；
- `close()`：释放资源。

光交换层另外负责：

- 拓扑和端口状态；
- circuit 建立、保持和拆除；
- reconfiguration latency；
- 链路冲突和队列；
- KV 流量与计算阶段联合调度。

## 8. 分阶段实施计划

### Phase 0：仓库和接口

- 创建 Python 包和统一配置；
- 定义 Engine、Scheduler、KVManager、KVTransport 接口；
- 建立单元测试、benchmark 和文档规范。

### Phase 1：单卡 dense 基线

- Qwen3-0.6B；
- `tp=1, pp=1, dp=1`；
- V3 风格 KV Cache 和 FlashAttention；
- 正确性、TTFT、TPOT、吞吐基线。

### Phase 2：PD 分离

- PrefillWorker 和 DecodeWorker；
- 独立请求队列；
- KV 注册、就绪和转移状态；
- LocalKVTransport 端到端闭环。

### Phase 3：本机 KV 传输

- CUDA IPC、GPU P2P 和 NCCL 后端；
- 传输与 decode 计算重叠；
- KV block 校验和故障恢复。

### Phase 4：多卡并行

- V4 风格 TP、PP、DP；
- PD worker placement；
- 每个副本的 KV namespace 和跨副本迁移。

### Phase 5：RDMA 和光交换模拟

- RDMA transport；
- OCS topology simulator；
- circuit scheduling；
- 带宽、切换时延和拥塞实验。

### Phase 6：真实光交换设备

- 对接控制器 API；
- 端口配置和 circuit 生命周期；
- 真实设备故障、重配置和恢复测试。

### Phase 7：MoE 与量化

- EP/MoE；
- FP8/NVFP4；
- 在不改变 PD/KV/transport API 的前提下接入模型和算子插件。

## 9. 第一阶段明确不做的内容

- 不先实现 OpenAI 完整服务协议；
- 不先接真实光交换硬件；
- 不先整合 MoE 和 NVFP4；
- 不把 V0～V4 复制为多个产品版本；
- 不把传输后端逻辑写入 Scheduler 或 KVManager；
- 不以单个 kernel benchmark 代替端到端评估。

## 10. 性能与正确性指标

每次实验至少记录：

- 模型、dtype、量化方案；
- GPU、CPU、显存和拓扑；
- prompt tokens、output tokens、并发数；
- TTFT、TPOT、E2E latency、吞吐；
- KV 命中率、KV block 数和传输字节数；
- 传输排队、传输、切换和重叠时间；
- 输出 token 一致性和数值误差；
- 源码版本和完整配置。

正确性分层：

```text
算子级 → KV 写入/读取 → 单请求 → 连续 batching
→ PD 传输 → 多卡并行 → 光交换调度
```

## 11. 第一阶段最小可运行目标

```text
单卡 Qwen3-0.6B
  → V4 风格 Engine/Core/Worker
  → V3 风格 Paged KV Cache
  → Prefill / Decode 分离接口
  → LocalKVTransport
  → 可重复 benchmark
```

完成这个闭环后，再逐步替换 LocalKVTransport 为 CUDA IPC、NCCL、RDMA 和光交换后端。
