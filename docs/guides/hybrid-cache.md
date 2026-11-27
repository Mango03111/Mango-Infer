# 在 Qwen3.5 上使用混合前缀缓存

Qwen3.5 的全注意力层保存 KV 页，Gated DeltaNet 层保存卷积历史和递归矩阵。请求命中时，MangoInfer 同时恢复这两种缓存。短于或等于一个 KV 页的输入不会命中；服务会留出至少一个 prompt token 重新计算首个输出的 logits。相同服务进程中的后续请求可以复用完整快照。

## 启动服务

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_INDEX" mango-serve \
  --model "$HOME/llm_model/Qwen3.5-0.8B" --device cuda:0 \
  --host 127.0.0.1 --port 8003 --dtype bfloat16 \
  --attention flash --fast-ops --cuda-graph \
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --num-blocks 64 --prefix-backend radix --kv-policy dynamic --capacity-action preempt
```

`--prefix-backend hash` 与 `radix` 在混合模型上都启用同一个稀疏精确索引。`none` 不留快照。`--kv-policy reserved` 可以保留前缀缓存并采用保守的页容量预留；`dynamic` 按 token 进度分配 KV 页。动态模式下，选择 `preempt` 时高优请求可在页或并发槽不足时抢占；被抢占者随后恢复已有快照并重放剩下的 token。没有快照时从空状态重算。模型依旧使用同步 Decode；可追加 `--compile-prefill`，但首次编译会增加延迟。安装依赖见 [Qwen3.5 启动记录](../development/pull_requests/0040-qwen35-hybrid-text.md#启动)。

状态槽位分为正在运行的请求、可选的 Graph 捕获和前缀快照。快照池最多 16 槽，默认按 64 MiB 预算，至少容纳一个快照；Qwen3.5-0.8B BF16 分配 3 槽。冷缓存可能使 Prefill 在倒数一个可复用页边界多切一次。快照满或 KV 页不足时，服务逐出冷快照及其缓存引用；活跃请求仍然持有自己的 KV 页。缓存关闭时不分配快照池。

## 验证

对同一运行中的服务发送两次相同的长请求，比较 `/metrics` 中的变化。FlashAttention 默认页大小为 256 token，测试输入应超过 256 token，并留出生成长度。`prefix_hit_tokens` 与 `saved_prefill_tokens` 统计实际复用的 prompt token；`recurrent_cached_snapshots`、`recurrent_snapshot_slots`、`recurrent_snapshot_bytes` 和 `recurrent_snapshot_evictions` 反映快照池。所有请求完成后，`recurrent_free_slots` 应等于 `recurrent_total_slots`；已经缓存的页仍可能占用驻留显存。

```bash
curl -fsS http://127.0.0.1:8003/metrics | jq '{prefix_hit_tokens, saved_prefill_tokens,
  recurrent_cached_snapshots, recurrent_snapshot_slots, recurrent_snapshot_bytes,
  recurrent_snapshot_evictions, recurrent_free_slots, recurrent_total_slots,
  preemptions, recomputed_tokens, recompute_cache_hit_tokens}'
```
