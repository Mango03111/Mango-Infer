# PR #36 · 单机在线 DP 请求分流

阶段 2.4 完成 Issue #26 的在线请求路由。`AsyncEngine.from_pretrained` 在 `data_parallel_size > 1` 时创建本机副本；`mango-serve` 仍监听一个端口。HTTP 和 Python 异步调用支持完整结果和流式结果。普通文本生成仍使用模型的 chat template，OpenAI Completions 接收普通文本续写，Chat Completions 渲染消息模板。

每个副本有独立的引擎、批调度器和 KV 池。路由根据在途请求数选择健康副本，负载相同时轮转。入口生成全局请求 ID 并保留请求归属，终态后解除绑定。达到全局在途请求上限时返回 HTTP 429。每条流有有界队列，队列溢出时取消该请求并发送完整终态，供客户端按 offset 重建。客户端断连触发归属副本的取消，副本确认后释放入口名额。副本进程退出时，其请求以失败终态结束，其他副本继续接收请求。已发送响应头的流通过协议终态传递故障。

在线部署范围为单机、`TP=PP=1` 和未量化模型。单副本或原有分布式基准继续使用 `Engine`。组合并行、多机路由与自动重启副本仍是后续扩展项。[启动和监控指南](../../guides/online-data-parallel.md)

## HTTP 对比

2026-11-26 在 Qwen3-0.6B FP16、RTX 4090 上运行。单副本和 DP2 共享同一张基准 GPU，DP2 加用另一张同型号 GPU。两组均开启 FlashAttention、fast ops 和 Decode CUDA Graph。每副本最多 4 个同时执行的请求、32 个 KV 页，每页 256 token。通过 HTTP 发起相同的 17 token 提示词，贪心输出 64 token，以 NDJSON 逐 token 传输。每组先预热，再进行三轮，每轮测量 24 个请求。吞吐取三轮中位数，延迟列取各轮 p50 的中位数。

| 客户端并发 | 单副本 tok/s | DP2 tok/s | TTFT p50 单副本 → DP2 | TPOT p50 单副本 → DP2 | 端到端 p50 单副本 → DP2 |
|---:|---:|---:|---:|---:|---:|
| 1 | 364.04 | 293.70 | 23.83 → 52.56 ms | 2.38 → 2.62 ms | 174.87 → 217.68 ms |
| 4 | 1125.19 | 1074.43 | 53.06 → 40.22 ms | 2.75 → 3.12 ms | 225.59 → 228.25 ms |
| 8 | 972.45 | 1937.77 | 289.05 → 54.36 ms | 3.71 → 2.98 ms | 523.08 → 242.13 ms |

432 个测量请求均成功并生成 64 token。并发 8 时 DP2 聚合吞吐为单副本 1.99 倍，TTFT p50 下降约 81%。并发 1 时单个请求只在一个副本运行，进程转发的额外开销可见。请求较少时，DP2 会把批量分到两个 GPU，单卡较大的批量仍可能实现更高吞吐。测试结束时所有 KV 页均空闲，单副本回收 32 页，DP2 回收 64 页。含预热在内，DP2 两个副本各完成 127 个请求。

## 功能与故障验证

- 并发的四个 HTTP 请求得到四个不同的 ID，每个请求只有一个终态，固定输入的 64 个生成 token 保持一致；普通响应与流式响应 token 一致。
- Chat Completions SSE 结束时发出一次 `[DONE]`。客户端主动关闭长输出后，取消计数递增，64 个 KV 页全部回收。
- 主动终止承接生成的副本后，在途长请求收到唯一失败终态，另一个副本继续完成新请求。两副本均退出后，readiness 和新请求均返回 503。
- 本地集成覆盖全局容量拒绝、已过期请求、GPU 无关的双进程运行及退出清理。`make check` 结合单卡 A100 通用回归运行。

## 复现

按[在线 DP 指南](../../guides/online-data-parallel.md) 指定两张同型号空闲 GPU 和模型。先以 `--data-parallel-size 1` 启动，再以 `--data-parallel-size 2` 独立启动。两次都加入 `--dtype float16 --attention flash --fast-ops --cuda-graph --num-blocks 32 --max-num-seqs 4`，将服务端口传给客户端。

```bash
python benchmarks/throughput/online.py --url http://127.0.0.1:8003 \
  --interface native --stream --requests 24 --concurrency 8 --warmup 4 \
  --prompt 'Explain key value caching in one paragraph.' --output-tokens 64 \
  --out /tmp/mango-online-dp.json
python -m pytest -q tests/integration/test_dp_engine.py
```

逐请求数据、各副本的 KV 使用情况和故障结果见 [online-dp.json](../../../benchmarks/reports/pr-0036/online-dp.json)。
