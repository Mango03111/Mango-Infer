# PR #13：标准文本接口与对话输入

阶段 10.2；分支 `feature/openai-serving`。最终通过一个功能 commit 合入。

## 支持范围

新增标准文本兼容子集：

- `GET /v1/models` 返回当前模型别名。
- `POST /v1/chat/completions` 接收 system/user/assistant 纯文本 messages，调用 tokenizer 的 chat template。
- `POST /v1/completions` 接收原始 prompt，直接编码，不套 chat template。
- 完整 JSON 和 SSE；SSE 使用 `data: ...\n\n`，终态后发送 `data: [DONE]`。
- `model`、`max_tokens`/`max_completion_tokens`、`temperature`、`top_p`、`top_k`、`seed`、`stop`、`stop_token_ids`、`thinking`。
- n 只能为 1；文本 choices、finish_reason 和 usage。

`thinking=false` 通过 `enable_thinking=False` 传入 chat template，并在协议层去除
`<think>...</think>`；缺少结束标签时会隐藏未完成的思考段，避免流式输出泄漏思考内容。
`thinking=true` 或缺省值保留模板生成的文本。其他模型若不接受该模板参数会返回明确执行错误。

工具调用、多模态 content、logprobs、suffix、custom response format 和多候选均明确返回
`invalid_request_error`。错误响应统一包含 `error.message/type/param/code`，开流前使用 HTTP
状态码；开流后使用 SSE 错误事件和唯一 `[DONE]` 结束。

## 停止条件

停止字符串在 SSE 中最多缓存最长 stop 字符串长度减一的正文，防止跨块或同块 stop 泄漏；
命中后发送 stop 前正文和 `finish_reason=stop`。`stop_token_ids` 检查生成 token，命中后用
Engine tokenizer 重新解码去除停止 token 的正文。usage 记录实际推理生成 token 数；停止条件
是协议适配层行为，未改变 Runtime 的采样调度。

## 代码位置

- `mango/entrypoints/openai/protocol.py`：请求验证、采样映射和能力范围。
- `mango/entrypoints/openai/api_server.py`：HTTP/SSE 协议转换、thinking、stop、usage。
- `mango/entrypoints/service.py`：将 `/v1/*` 与原生 `/generate` 共用一个 ASGI worker。
- `mango/models/tokenizer.py`：允许模板参数透传。
- `mango/engine/engine.py`、`async_engine.py`、`worker.py`：统一文本/对话编码和 tokenizer decode，仍由 owner thread 执行。

原生 `/generate`、v2 增量 NDJSON、CLI 三种流式模式保持兼容。标准接口没有复制 Runtime
或直接访问跨线程状态。

## 验证

CPU 全套测试：327 passed，69 skipped；其中阶段新增协议测试覆盖：

- chat template 与 thinking 参数透传；
- raw completion 不套模板；
- 完整 JSON、SSE、`[DONE]`；
- stop 字符串和 token ID 校验；
- 跨块 stop 不泄漏；
- usage、模型别名、未知字段、冲突参数、不支持能力和规范错误。

真实 GPU smoke 使用物理 GPU 2、Qwen3-0.6B、临时端口 8004 验证：

- `/v1/models` 返回 `Qwen3-0.6B`；
- chat 完整响应成功，`thinking=false` 输出不含 `<think>`；
- chat SSE 返回增量内容、终态和 `[DONE]`；
- raw completion 保留原始 prompt 语义；
- stop=Cache 时响应正文未泄漏 stop 字符串。

性能适配测试：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/openai.py \
  --model /home/antl/llm_model/Qwen3-0.6B --tokens 32 --repeats 3 \
  --out /tmp/mango-openai-10.2.json
```

它比较相同输入下原生 `/generate`、标准完整 JSON 与标准 SSE 的真实 loopback HTTP
开销，记录完成延迟、首个 SSE 事件延迟、响应字节和事件数。原生 `/generate` 的默认
Qwen3 模板参数与标准接口显式 `thinking=false` 不完全相同，因此性能脚本只要求标准
完整 JSON 与标准 SSE 文本一致；原生结果用于传输/延迟参考，不把两者文本哈希强行作为
相同语义的正确性判据。结果用于衡量协议适配开销，不表述为模型吞吐提升。

## 限制与后续

本阶段不实现工具调用、多模态、n>1、SSE 之外的 WebSocket，也不改变 tokenizer 的增量
解码机制。请求触发在线日志和周期指标属于 10.3；Prometheus 及并发压测属于 10.4。

## 已测结果

CPU 全套回归为 **327 passed / 69 skipped**，GPU 集成为 **69 passed / 35 warnings**。
物理 GPU 2 上的 Qwen3-0.6B 临时服务验证了模型列表、chat 完整响应、chat SSE、raw
completion、`thinking=false` 和 stop 字符串。标准接口适配 smoke 的 32 token 结果保存在
`benchmarks/reports/pr-0013/openai.json`；完整 JSON 与 SSE 文本哈希一致。原生 `/generate`
与标准 chat 的文本可能因 thinking 默认值不同而不同，报告只将原生接口作为传输/延迟参考。

当前运行在 8003 的旧服务没有重启；10.2 验证使用临时端口 8004，验证结束后已关闭。
