# PR #17：在线指标与真实 HTTP benchmark

阶段 10.4，分支 `feature/serving-observability`。本阶段最终通过一个功能 commit 合入 `master`。

## 问题与结果

阶段 10.3 已经提供请求触发的生命周期日志和周期在线快照，但指标仍主要存在于日志字段中，缺少可抓取的聚合数据源和可复用的真实 HTTP 压测工具。本阶段在同一 `ServingStats` 数据源上增加有界 Counter、Gauge、Histogram，提供 Prometheus 导出，并补充 TTFT、TPOT 和完成延迟统计。原有 `/metrics` JSON 字段保持可用，新增 serving 聚合放在 `serving` 字段中。

## 实现内容

- `mango/observability/metrics.py`
  - 固定标签集合：`kind` 与 `status`；请求 ID 不作为标签。
  - 固定延迟桶，避免请求数增长导致原始样本无限保留。
  - 统一请求终态、输入/输出 token、活动/等待请求、KV 使用、前缀命中、抢占、重计算和延迟指标。
  - 输出 JSON 快照和 Prometheus 0.0.4 文本格式。
- `mango/observability/serving.py`
  - 请求开始、token 观察和终态事件同时更新日志窗口与聚合指标。
  - TTFT 在首次生成 token 被观察时记录，不受流式合并发送间隔影响。
  - TPOT 使用首 token 后到完成的时间除以剩余输出 token 数。
  - 指标抓取只读取当前快照，不启动请求触发的在线日志任务。
- `mango/entrypoints/service.py`
  - `/metrics` 返回兼容的 Engine JSON 加 `serving` 聚合。
  - 新增 `GET /metrics/prometheus`，独立返回 Prometheus 文本。
- `benchmarks/throughput/online.py`
  - 使用真实 localhost HTTP，支持 native、`/v1/chat/completions`、`/v1/completions`。
  - 支持完整/流式响应、并发、请求到达间隔、慢消费者和提前断连。
  - 记录客户端完成延迟、首个响应/token 时间、TPOT、输出 token、响应字节、响应块和错误。
  - Warmup 样本与稳态样本分离，吞吐使用整个测量窗口计算。

## 指标口径

服务端直方图的完成延迟从 `ServingStats.begin` 到终态开始，OpenAI 适配器包含请求编码和提交前后的服务端处理，原生 `/generate` 在提交成功后开始统计；因此它们适合各自接口内比较，不应直接当作完整客户端 wall time。客户端 benchmark 的 wall time 包含 HTTP、JSON/SSE 解析和响应读取。

TTFT 是服务端首次观察到生成 token 的时间。流式接口的合并发送只影响传输块数和客户端时间，不改变 TTFT。TPOT 不把多 token 合并块的块间隔当作逐 token ITL；只有能够得到 token 数的样本才计算 TPOT。OpenAI 流式请求启用 `include_usage` 以获得终态 token 数。

## 验证

CPU 单元和集成测试：

```text
334 passed, 69 skipped
```

变更文件 Ruff、语法检查和 `git diff --check` 均通过。GPU2 上使用 FlashAttention、fast-ops、CUDA Graph 和 async decode 启动服务，真实 HTTP smoke 通过：

- native 完整响应：3/3 成功，16 token，客户端 p50 延迟约 55 ms。
- Chat 流式响应：3/3 成功，2 并发，16 token，客户端 p50 TTFT 约 26.7 ms，p50 TPOT 约 6.6 ms。
- Completions 完整响应：2/2 成功，16 token。
- `/metrics` 返回 Engine 字段和 `serving` 聚合；`/metrics/prometheus` 返回 200 和直方图文本。

原始报告：[`benchmarks/reports/pr-0017/`](../../benchmarks/reports/pr-0017/)。这些是功能和统计边界 smoke，不是对不同运行配置的吞吐承诺；正式 before/after 需要固定同一模型、GPU、启动参数、模板、warmup、并发和请求负载。

## 已知边界

当前直方图使用固定桶，JSON 中的 p50/p90/p99 是桶上界近似值；请求到达率是 benchmark 客户端控制的本地时间间隔，不是生产流量模型。下一阶段处理统一启动配置、Docker 镜像、权重挂载、预热和优雅退出。
