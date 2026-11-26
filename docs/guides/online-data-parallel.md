# 单机在线数据并行

在一个 HTTP 端口后运行多个模型副本。每个副本加载完整模型，使用自己的调度和 KV Cache。服务优先选择待处理请求较少的副本，负载相同时轮流分配。请求在提交后归属同一个副本，普通响应、NDJSON 和 OpenAI SSE 使用相同的路由。

```bash
export CUDA_VISIBLE_DEVICES=0,1  # 改为本机两张空闲 GPU 的序号或 UUID
export MODEL=/path/to/model
mango-serve --model "$MODEL" --device cuda --data-parallel-size 2 \
  --max-num-seqs 4 --max-requests 32 --host 127.0.0.1 --port 8003
```

用一个 `mango-serve` 进程启动，由它创建并回收副本进程。`--device cuda` 从第一个可见设备开始映射，`--device cuda:N` 从可见设备中的第 N 个开始。`--max-num-seqs` 是每个副本的批量上限，`--max-requests` 是所有副本一共允许的在途请求数。达到后返回 HTTP 429。启用 `--warmup-tokens` 时，启动阶段会在每个副本上运行预热请求。

```bash
curl -N http://127.0.0.1:8003/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"请解释 KV Cache。","stream":true,"sampling":{"max_new_tokens":128}}'
curl http://127.0.0.1:8003/metrics
```

`/metrics` 的 `dp_replicas` 列出各副本的状态、在途请求和引擎指标。汇总 KV 占用按页加权，前缀命中率用总命中 token 数除以总查询 token 数。`/metrics/prometheus` 暴露 `mango_dp_ready_replicas`、`mango_dp_inflight_requests` 和 `mango_dp_failed_requests`。指标采样超过两秒时，返回该副本最近一次采样。

客户端断连后，服务向请求所属副本发送取消指令。在运行中退出的副本会从路由移除，其在途请求收到失败终态，健康副本可以继续处理新请求。仅有部分副本健康时 `/health/ready` 仍返回 200，全部副本退出则返回 503。重建已失败的副本需要重启服务。

本路径支持单机、未量化模型和 `TP=PP=1`，每个 CUDA 副本使用一个独立 GPU。多机或在线 DP 与 TP/PP 的组合属于后续验证范围。
