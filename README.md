<p align="center">
  <img src="docs/assets/logos/Mango-Infer-logo.png" alt="Mango-Infer logo" width="62%">
</p>

<p align="center">
  <strong>面向大模型在线推理、KV Cache 管理与数据中心互连研究的推理框架</strong>
</p>

<p align="center">
  <a href="https://github.com/Mango03111/Mango-Infer"><img alt="GitHub repository" src="https://img.shields.io/badge/GitHub-Mango03111%2FMango--Infer-181717?logo=github"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.4+" src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="CUDA GPU execution" src="https://img.shields.io/badge/CUDA-GPU%20execution-76B900?logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
</p>

<p align="center">
  <a href="https://github.com/Dao-AILab/flash-attention"><img alt="Optional FlashAttention" src="https://img.shields.io/badge/Optional-FlashAttention-6E7781"></a>
  <a href="https://github.com/flashinfer-ai/flashinfer"><img alt="Optional FlashInfer" src="https://img.shields.io/badge/Optional-FlashInfer-6E7781"></a>
</p>

<p align="center">
  <a href="docs/README.md"><strong>文档导航</strong></a> ·
  <a href="docs/architecture/ARCHITECTURE_PLAN.md"><strong>架构规划</strong></a> ·
  <a href="docs/development/ROADMAP.md"><strong>开发路线图</strong></a> ·
  <a href="docs/development/pull_requests/README.md"><strong>开发与测试记录</strong></a>
</p>

---

Mango-Infer 当前提供单卡 Qwen3 和 Qwen3.5 文本推理、连续 batching、Paged KV Cache、本地前缀缓存、请求调度、流式生成和在线服务，并包含 MoE、TP/PP/DP 与 dense FP8 的阶段性实现。项目仍在积极开发中，相关能力的限制和验证范围以文档中的状态说明为准。

当前开发重点是完善 PD 分离之前的功能、硬件验证和性能优化。PD 分离、跨设备 KV 传输和光交换网络调度尚未实现。

## 能力概览

| 领域 | 当前能力 | 状态说明 |
|---|---|---|
| 单卡推理 | Qwen3 dense、Prefill/Decode、连续 batching、Paged KV | 已实现并有 GPU 测试 |
| 混合架构 | Qwen3.5 文本推理，Paged KV 与 Gated DeltaNet 状态 | Qwen3.5-0.8B 单卡 eager、CUDA Graph Decode、编译 Prefill、[前缀复用与抢占恢复](docs/guides/hybrid-cache.md)已实机验证 |
| 调度与 KV | CPU Scheduler、Hash/Radix 前缀缓存、容量管理、抢占和重计算 | 已实现；收益依负载而异 |
| 执行优化 | FlashAttention、FlashInfer fast ops、CUDA Graph、compiled Prefill、异步 Decode | 需要匹配的 CUDA、PyTorch 与 GPU 软件栈 |
| 服务 | 原生流式接口、文本生成 API、OpenAI 风格文本接口、Prometheus 指标 | 工具调用尚未实现 |
| MoE | Qwen3-MoE 单卡执行后端，支持 Triton Decode 和 CUDA Graph | Qwen3-30B-A3B BF16 已在 A100 80GB PCIe 验证。MoE Decode 图覆盖 batch 1–4 |
| 多卡 | TP、PP、DP 基础执行 | rank-local 权重/KV 分片、DP 在线请求路由及部分执行组合仍待完善 |
| 量化 | dense Qwen3 fine-grained FP8 | 单卡路径已实现；当前测试显示显存下降、吞吐低于 BF16 |
| PD / 网络传输 | 规划中的 Prefill/Decode 分离、KV 传输与光交换调度 | 尚未实现，暂不在当前开发范围 |

## 快速开始

建议使用 Python 3.12。基础安装：

```bash
python -m pip install -e .
```

需要在线服务或优化算子时安装对应依赖组：

```bash
python -m pip install -e '.[serve,optimized]'
```

在本地模型目录上启动单卡推理：

```bash
CUDA_VISIBLE_DEVICES=0 mango \
  --model /path/to/Qwen3-model \
  --device cuda:0 \
  --dtype bfloat16 \
  --attention sdpa \
  --prompt '请解释 KV Cache。' \
  --max-new-tokens 64
```

`CUDA_VISIBLE_DEVICES` 选择宿主机可见的 GPU；进程内设备编号会从 `cuda:0` 重新开始。`sdpa` 是 PyTorch 路径；使用 `--attention flash`、`--fast-ops` 或 CUDA Graph 前，请先安装并验证兼容的 GPU 依赖。更多服务、Docker 和配置用法见[文档导航](docs/README.md)。

单卡 Qwen3-MoE 使用 `--attention flash --cuda-graph` 时会自动选择 Triton 专家后端，适用于支持 FP16/BF16 的 NVIDIA SM 8.0 及以上设备。`--moe-decode-backend triton` 可在关闭图时使用同一后端。大于 4 的 Decode 批次使用 PyTorch eager。见 [A100 验证记录](docs/development/pull_requests/0031-a100-moe-validation.md)。

Qwen3.5 文本推理需要 Transformers 5.2 及以上。`pip install -e '.[hybrid,serve]'` 安装在线服务和可选的 Triton 递归后端。启动命令与实机性能见 [Qwen3.5 验证记录](docs/development/pull_requests/0040-qwen35-hybrid-text.md)。

## Python API

```python
from mango.engine import Engine, EngineArgs

engine = Engine.from_pretrained(
    EngineArgs(
        model="/path/to/Qwen3-model",
        device="cuda:0",
        dtype="bfloat16",
        attention_backend="sdpa",
    )
)
try:
    result = engine.generate("请解释 KV Cache。", max_new_tokens=64)
    print(result.text)
finally:
    engine.close()
```

## 开发与验证

```bash
make check PYTHON=python
git diff --check
```

GPU 集成测试默认跳过。针对空闲 GPU 的测试方式、benchmark 入口和性能结果集中索引在[开发文档](docs/development/README.md)与[PR 记录](docs/development/pull_requests/README.md)。

## 文档

- [文档导航](docs/README.md)：架构、开发、服务、Docker 与 benchmark 文档入口。
- [架构规划](docs/architecture/ARCHITECTURE_PLAN.md)：当前模块边界及尚未实现部分的目标设计。
- [当前路线图](docs/development/ROADMAP.md)：PD 分离之前的开放缺口与后续范围。
- [封存路线图](docs/development/ROADMAP_ARCHIVE.md)：此前分阶段计划及历史进度。
- [开发流程](docs/development/README.md)：测试、提交和 PR 约定。
- [协作贡献流程](docs/development/contribution-workflow.md)：任务认领、并行协作、审阅和阶段交付规则。
