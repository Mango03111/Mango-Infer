# PR #19：通用 Docker 运行时加固

状态：Draft，待合并

PR：[#19](https://github.com/Mango03111/Mango-Infer/pull/19)

## 目标

在不绑定任何宿主机路径、用户名或物理 GPU 编号的前提下，修正当前容器运行时的通用性和可复现性问题，为后续多进程、多卡和 HTTP 服务能力保留稳定接口。

## 实现内容

- Compose 删除宿主机模型目录和固定 GPU 的默认值：模型目录必须通过 `MANGO_MODEL_DIR` 注入，GPU 通过 `MANGO_GPU_IDS` 注入；容器内统一使用可见设备的逻辑 `cuda:0`。
- Dockerfile 增加 `MANGO_EXTRAS` 构建参数，默认安装 `serve,optimized`，使默认的 FlashAttention、FlashInfer 和 CUDA Graph 配置与镜像依赖保持一致；也可以构建只含 `serve` 的便携镜像。
- 将模型、Hugging Face、Torch、TorchInductor 和 Triton 缓存统一映射到 `/cache`，由 `MANGO_CACHE_DIR` 持久化。
- Compose 增加 host IPC、共享内存、memlock、stack 和可覆盖的 NCCL 诊断参数，为后续 TP/PP/DP 和多进程执行保留运行时条件。
- 本机启动脚本默认用 `tee` 保存 stdout/stderr；日志脚本支持本机日志文件和 `docker logs` 两种方式，避免跟踪不存在的日志文件。
- README 和路线图移除容器示例中的特定宿主机路径/GPU 编号，并记录后续三个在线服务小阶段：服务探针、HTTP 控制和工具/结构化接口。

## 参数约定

```bash
MANGO_MODEL_DIR=/path/to/model-root \
MANGO_GPU_IDS=0 \
MANGO_MODEL=/models/Qwen3-0.6B \
MANGO_CACHE_DIR=/path/to/cache \
docker compose -f docker/compose.yaml up --build
```

`MANGO_GPU_IDS` 只负责宿主机可见 GPU，容器内设备从 `cuda:0` 开始重新编号。多卡场景可以传入由 NVIDIA Container Toolkit 支持的设备列表或 UUID；当前 Engine 仍然只执行单卡推理。

## 验证

- `make check`：340 passed，70 skipped。
- 新增 Docker 静态测试：检查无宿主机路径/GPU 固化、Compose 环境注入、只读模型挂载和缓存变量。
- Compose `config` 使用临时模型目录与 GPU 列表验证通过。
- 启动脚本使用 fake Python 验证 stdout/stderr 能写入日志文件。
- Shell 脚本语法检查通过。
- Ruff 对新增测试和本阶段相关入口通过。
- `docker build --check` 已发起，但当前环境访问 Docker Hub `python:3.12-slim` 元数据超时；未执行实际镜像构建或 GPU 容器吞吐测试。

## 后续工作

本 PR 不实现以下功能，只在路线图中登记：

- 独立 liveness/readiness、版本和服务信息接口；
- API Key、TLS/CORS、request ID、访问日志和请求超时；
- 工具调用、结构化输出和 Responses API。
