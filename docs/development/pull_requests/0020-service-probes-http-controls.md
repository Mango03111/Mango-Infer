# PR #20：在线服务探针与 HTTP 控制

状态：已合并

## 目标

为在线服务补齐可被容器编排系统直接使用的健康探针，并建立轻量、可配置的 HTTP 控制边界。服务监控可以区分进程存活和模型是否就绪；调用方可以通过请求标识、API Key、CORS 和超时配置管理请求生命周期。

## 实现内容

### 服务探针

- `GET /health/live`：只表示 ASGI 进程可以响应，始终返回 200。
- `GET /health/ready`：表示 Engine 已完成启动并可以接受请求；未启动时返回 503。
- `GET /health`：保留为 readiness 兼容别名。
- `GET /version` 和 `GET /server_info`：返回服务版本、模型名和当前 ready 状态。
- Compose 健康检查切换到 `/health/ready`，避免容器在模型尚未加载完成时被判定为可用。

### HTTP 控制

- API Key：`--api-key` 可重复指定；支持 `Authorization: Bearer <key>` 和 `X-API-Key`，仅保护 `/generate` 与 `/v1/*`，探针和指标保持可抓取。
- 请求标识：接受调用方的 `X-Request-Id`，缺失或不合规时生成 `req-<uuid>`；所有 HTTP 响应返回该标识。
- CORS：通过 `--cors-origin` 可重复配置允许来源，支持预检请求和标准方法/请求头响应。
- 请求限制：`--max-body-bytes` 限制原生生成接口请求体大小，超限返回 413。
- HTTP 超时：`--http-timeout-seconds` 对完整 ASGI 请求设置上限，超时且尚未开始响应时返回 504；流式响应已经开始后由服务关闭当前请求并执行 Engine 清理。
- 优雅退出：`--shutdown-timeout-seconds` 限制 lifespan 关闭阶段等待 Engine 清理的时间。
- 反向代理和日志控制：`--root-path` 传递给 Uvicorn，`--disable-access-log` 控制 Uvicorn 访问日志。

### 配置与维护性

- `configs/serving/default.toml` 和 `configs/serving/docker.toml` 增加上述服务选项，默认不启用 API Key 和 CORS，不写入任何凭据。
- 配置键继续由 `mango.entrypoints.config` 统一校验，CLI 与 TOML 共用同一组字段。
- 认证、请求 ID、CORS 和超时均在服务入口集中处理，OpenAI 兼容接口和原生接口保持同一行为。

## 启动示例

```bash
mango-serve \
  --model /models/Qwen3-0.6B \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 8003 \
  --api-key "$MANGO_API_KEY" \
  --cors-origin https://client.example \
  --http-timeout-seconds 120 \
  --shutdown-timeout-seconds 30
```

探针检查：

```bash
curl -i http://127.0.0.1:8003/health/live
curl -i http://127.0.0.1:8003/health/ready
curl -i http://127.0.0.1:8003/version
```

带请求标识和 API Key 的请求：

```bash
curl -i http://127.0.0.1:8003/v1/models \
  -H "Authorization: Bearer $MANGO_API_KEY" \
  -H 'X-Request-Id: client-42'
```

## 验证

- `PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q`：CPU 单元和集成回归通过，GPU 测试按当前资源条件跳过。
- `PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q tests/unit/test_service.py tests/unit/test_entrypoint_config.py`：探针、认证、请求 ID、CORS、超时和配置加载通过。
- `PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python -m compileall -q mango tests benchmarks`：通过。
- `ruff check`：相关入口和测试通过。
- `git diff --check`：通过。

## 已知边界

- API Key 是应用层认证，TLS 仍应由反向代理或网关终止；服务本身不保存凭据文件。
- 当前超时控制覆盖 HTTP 请求生命周期；已经发送响应头的流式连接只能被安全取消，不能重新发送 HTTP 错误响应。
- `root_path` 由 Uvicorn 负责代理前缀处理，原生 ASGI 路由保持固定的 `/health`、`/generate` 和 `/v1/*` 路径。

## 提交与合并

- 分支：`feature/service-probes-controls`
- PR：[#20](https://github.com/Mango03111/Mango-Infer/pull/20)
- 最终功能提交：`88a1375 feat: add service probes and HTTP controls`
- 合并策略：PR #20 已以一个 squash commit 合入 `master`。
