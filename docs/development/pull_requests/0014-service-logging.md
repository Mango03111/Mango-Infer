# PR #16 — 统一日志与请求触发的在线统计

阶段 10.3；分支 `feature/service-logging`。本阶段通过一个最终功能 commit 合入主分支。

## 目标

为原生 `/generate` 和 OpenAI-compatible `/v1/*` 服务建立统一的请求日志与在线统计。在线统计严格按有效生成请求生命周期触发：服务空闲时不输出周期性零负载指标，首个生成请求登记后开始统计，最后一个请求结束后输出一次最终汇总并恢复静默。

## 实现

- 新增 `mango/utils/logging.py`：统一文本/JSON 日志格式、级别、stderr 输出和结构化字段。
- 新增 `mango/observability/serving.py`：维护请求窗口、终态计数、输入/输出 token、prompt/generation TPS，并复用 Engine `/metrics` 中的等待数、KV 使用、前缀命中、抢占和重计算字段。
- `GenerationService` 和 `OpenAIService` 共用同一个 `ServingStats`，覆盖原生 JSON、NDJSON、OpenAI JSON 和 SSE 请求。
- 有效生成请求登记时记录 `request started`；完成、失败、取消、超时和拒绝记录 `request finished`。
- 周期 `online stats` 任务仅在活动窗口存在时运行；健康检查、模型列表、无效请求和服务空闲不会激活它。
- 服务新增 `--log-level`、`--log-format`、`--online-stats-interval` 和 `--disable-online-stats`，启动时打印模型、设备、执行后端、端口和统计配置。
- 统计与日志在协议适配层采集，不修改 Scheduler、Runtime、GPU 执行和 KV 生命周期。

## 在线统计字段

窗口统计包含：

- `active_requests`、`waiting_requests`；
- `prompt_tokens`、`generation_tokens`；
- `prompt_tps`、`generation_tps`；
- `finished`、`failed`、`cancelled`、`timed_out`、`rejected`；
- `kv_usage_ratio`、`prefix_hit_ratio`、`preemptions`、`recomputed_tokens`；
- `final` 和 `window_seconds`。

窗口计数和进程累计状态分离，窗口重置不会清理前缀缓存、模型状态或 Engine 历史。

## 使用方式

```bash
/home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.service \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda:0 --host 127.0.0.1 --port 8003 \
  --log-format json --online-stats-interval 1
```

关闭在线统计但保留启动和请求日志：

```bash
... --disable-online-stats
```

## 验证

- 阶段专属观测测试：2 passed；
- 服务与 OpenAI 协议回归：13 passed；
- CPU 全套测试：328 passed，70 skipped；
- GPU 测试未执行，避免占用当前被其他服务使用的 GPU。

覆盖内容包括：空闲静默、首个请求触发、周期输出、最终汇总、再次请求重新开启窗口、请求终态只计一次，以及无效请求和健康检查不触发统计。

## 限制

本阶段不新增 Prometheus 导出、通用并发压测或工具调用；这些内容分别属于 10.4 和后续工具调用 Issue。日志字段和统计口径后续可在 10.4 继续扩展，但不应重新建立第二套计数源。
