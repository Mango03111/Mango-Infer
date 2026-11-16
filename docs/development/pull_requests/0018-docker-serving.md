# PR #18：统一启动配置与 Docker 部署

状态：Draft，待合并

PR：[#18](https://github.com/Mango03111/Mango-Infer/pull/18)

## 目标

为本地单卡和容器场景提供一致的服务启动方式。模型、设备、端口、日志、在线统计、预热和运行时开关统一由 TOML 配置、环境变量和 CLI 参数管理，同时保留现有 Python 入口。

## 实现

- 新增 `mango.entrypoints.config`，读取 `configs/serving/` 下的 TOML，并按“内置默认值 → 配置文件 → 显式 CLI 参数”覆盖。
- 支持 `${NAME}` 与 `${NAME:-fallback}` 环境变量展开，未知配置表或键在启动前拒绝。
- `GenerationService` 增加可选启动预热；预热完成后才发送 ASGI startup complete，且不进入请求触发的在线统计。
- 服务入口支持 PID 文件，`SIGTERM` 由 Uvicorn/ASGI lifespan 传递到 Engine，关闭时清理 PID 文件并释放在途请求。
- 新增 `scripts/mango-serve-start`、`mango-serve-stop`、`mango-serve-logs`，覆盖本机启动、优雅停止和日志跟踪。
- 新增运行镜像、开发镜像和 Compose：模型权重只读挂载，缓存单独持久化，宿主机 GPU、端口和模型目录可通过环境变量设置，健康检查使用 `/health`。
- README 和路线图记录本机与 Docker 的复制运行命令、配置优先级、预热语义和已知边界。

## 验证

- `tests/unit/test_entrypoint_config.py`：配置表展开、环境变量替换、`--config` 两种写法以及未知键/表拒绝。
- `tests/unit/test_service.py`：服务 lifespan 预热在 startup complete 之前完成。
- `make check`：全量单元测试、集成测试收集和 Python 编译检查。
- `ruff check`：入口、配置和新增测试通过。
- Compose 文件和 Dockerfile 进行静态审阅；需要 NVIDIA Container Toolkit 的机器才能执行真实 GPU 构建、健康检查和吞吐对照。

## 启动示例

```bash
MANGO_PYTHON=/home/antl/hyx/env/mangoinfer/bin/python \
MANGO_CONFIG=$PWD/configs/serving/default.toml \
CUDA_VISIBLE_DEVICES=2 scripts/mango-serve-start

MANGO_MODEL_DIR=/home/antl/llm_model \
NVIDIA_VISIBLE_DEVICES=2 \
docker compose -f docker/compose.yaml up --build
```

容器和本机均通过 `GET /health` 判断就绪；服务请求仍使用 `/generate`、`/v1/chat/completions` 和 `/v1/completions`。在线指标只有请求到来时才输出，健康检查和 Prometheus 抓取不会改变该行为。

## 性能记录

本阶段没有在当前机器上执行新的吞吐结论：GPU 资源有其他服务占用，且 Docker GPU runtime 未作为仓库测试依赖。阶段验收关注启动可复现性、配置覆盖、健康检查、优雅退出和模型只读挂载。后续应在相同模型、模板、采样参数和 GPU 隔离条件下分别记录宿主机与容器的冷启动、预热后首请求和稳态吞吐。
