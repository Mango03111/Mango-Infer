# PR #22 · 参数化 Docker 构建与运行

阶段 10.5.3，基线 `c01faff`，分支 `feature/parameterized-docker-runtime`。
[GitHub PR #22](https://github.com/Mango03111/Mango-Infer/pull/22)

## 构建与运行

服务镜像以 `mango-serve` 作为入口。构建时可用 `BASE_IMAGE`、`PIP_INDEX_URL`、
`TORCH_INDEX` 和 `TORCH_VERSION` 选择基础镜像与依赖来源。只运行 HTTP 服务的镜像使用
`serve` 依赖组。`MANGO_EXTRAS=serve,optimized` 先安装 PyTorch，再安装用户传入的
`FLASH_ATTN_WHEEL`，或在包含 `nvcc` 的基础镜像里安装 FlashAttention 源码包。
项目依赖安装保留选定的 PyTorch 版本。基础镜像需要 Python 3.12 或以上、pip 和 apt。

部署阶段用 `docker run` 传入镜像、模型目录、GPU、端口和原生 Docker 参数。镜像名之后
的参数全部交给服务入口，沿用 10.5.2 的参数优先级和能力校验。Compose 使用已选定的镜像，
缺少镜像、宿主机模型目录、容器内模型路径或设备 ID 时直接给出缺失项。主机端口默认绑定
回环地址，Compose 的就绪检查读取容器端口。模型始终只读挂载，`/cache` 可通过命名卷
或绑定目录持久化。容器可用独立 IPC 与 `shm_size`，也可选共享宿主机 IPC。NCCL 和
`ulimit` 参数可由部署者设置。

| 输入 | 运行行为 |
|---|---|
| `docker run --gpus 'device=GPU-…'` 或 `MANGO_GPU_ID` | 由 NVIDIA 容器运行时暴露选定的物理卡。单卡在容器中为 `cuda:0`。 |
| `--model`、`--host`、`--port`、`--dtype` | 从 CLI 传给服务，容器默认监听 `0.0.0.0:8003`。 |
| `--max-model-len`、`--max-num-seqs`、`--max-num-batched-tokens` | 沿用上下文长度、批上限及 token 配额的参数别名。 |
| `--gpu-memory-utilization`、`--num-blocks`、`--kv-policy`、`--enable-prefix-caching` | 沿用显存与缓存策略，Hash/Radix 也可显式选择。 |
| `--attention`、`--cuda-graph`、`--compile-prefill`、`--fast-ops`、`--async-decode` | 交给引擎选择运行路径，需匹配镜像中的依赖及 GPU。 |
| `--tensor-parallel-size`、`--kv-cache-dtype` 等 | 由统一参数校验返回当前能力错误。 |

直接运行时容器名由调用者选定。`mango-serve-logs` 和 `mango-serve-stop` 通过
`MANGO_CONTAINER_NAME` 选择容器，从 Docker 读取日志或发送停止信号。宿主机上的
`mango-serve-start` 只有收到 `MANGO_CONFIG` 或 `--config` 时才加载 TOML。
开发镜像通过 `BASE_IMAGE` 复用选定的服务镜像并以 Bash 启动。
构建、运行、查看实际端口和日志、停止的完整命令见 [Docker 指南](../../../docker/README.md)。

参考本地 vLLM `92b52792da` 的 Dockerfile，使用服务 CLI 作为镜像入口，让镜像选择、
容器资源和推理参数沿用 Docker 标准命令。

## 在单卡上验收

RTX 4090、Qwen3-0.6B、Docker Engine 29.9.2、Compose 5.6.1。`pytest -q` 完整 GPU
回归 427 项通过、1 项跳过。Ruff、Python 编译、Shell 语法与两份 Dockerfile 的
`docker build --check` 通过。Compose 测试覆盖缺失输入、设备选择、只读挂载和端口映射。

| 验证项 | 实机结果 |
|---|---|
| 设备与挂载 | `docker run` 按 UUID、Compose 按物理索引选择同一张卡。直接运行时 `torch.cuda.device_count()` 为 1，逻辑设备为 `cuda:0`。模型挂载为只读，`/cache` 可写。 |
| 资源与端口 | 直接运行生效 768 MiB 共享内存。Compose 生效 512 MiB、memlock 与 stack 限额、`NCCL_DEBUG=INFO`。主机端口 18054 映射到容器端口 18055，`up --wait` 达到 `healthy`。 |
| HTTP | `/health/live`、`/health/ready`、`/server_info`、`/v1/models`、原生普通和流式生成、`/v1/completions`、聊天普通和 SSE 响应、JSON 和 Prometheus 指标均通过。 |
| HTTP 控制 | 缺失 API Key 返回 401，带 Bearer token 的请求通过。CORS 预检允许配置的来源，响应返回调用者的 `X-Request-ID`。 |
| 停止 | 直接运行与 Compose 均记录 `Application shutdown complete`。直接运行的退出码是 143，对应 SIGTERM。 |

运行计时使用本地 HTTP 客户端，固定英文提示、确定性采样、连续 7 次请求，每次生成
32 token，预热请求不计时。宿主机与直接运行容器使用相同的 BF16、SDPA、批大小和 KV 参数。
两组生成 token ID 的 SHA-256 一致。Compose 使用其默认引擎参数执行一次相同请求，
生成结果也一致。

| 运行方式 | PyTorch | 客户端中位耗时 | 总输出吞吐 |
|---|---|---:|---:|
| 宿主机 | 2.13.0+cu130 | 1,217.5 ms | 26.57 tok/s |
| Docker 服务镜像 | 2.6.0+cu124 | 1,133.7 ms | 28.20 tok/s |

两套环境使用不同 PyTorch 和 CUDA 版本，数据用于验证运行链路和生成一致性，无法隔离
容器本身的性能影响。原始数据见 [HTTP 采样结果](../../../benchmarks/reports/pr-0022/docker-http.json)。

## 镜像构建与验证范围

- 默认依赖组、`serve,optimized`（PyTorch 2.6.0+cu124，FlashAttention 2.8.3 wheel）和开发镜像均完成构建。默认依赖组也使用自定义 `BASE_IMAGE` 构建，并用于上述 `docker run` 与 Compose 的 GPU 验收。构建时显式传入 `PIP_INDEX_URL` 以使用可用的 PyPI 镜像。Dockerfile 保留通用默认值。
- 开发镜像通过绑定挂载启动，确认 Python 从 `/workspace/mango` 导入代码。服务镜像对 `--tensor-parallel-size 2` 返回明确的能力错误，退出码为 2。
- 优化镜像通过 `pip check`。宿主机 Docker 在后续创建容器时超时，已有镜像和 `python:3.12-slim` 的最小容器也会超时。优化镜像的 GPU 推理未完成，FlashAttention 源码构建和 FlashInfer JIT 仍需带有匹配 CUDA 工具链的镜像验证。

可按 [Docker 指南](../../../docker/README.md) 构建并分别经 `docker run` 和 Compose 启动。
服务就绪后可用以下请求复现实测输入。启动时如启用了 API Key，请添加对应的 Bearer 请求头。

```bash
curl -fsS "http://127.0.0.1:${MANGO_PORT:-8003}/health/ready"
curl -fsS "http://127.0.0.1:${MANGO_PORT:-8003}/generate" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain KV cache in one sentence.","sampling":{"max_new_tokens":32,"temperature":0,"ignore_eos":true}}'
curl -fsS "http://127.0.0.1:${MANGO_PORT:-8003}/metrics/prometheus"
```
