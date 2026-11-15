# PR #12：流式输出与终端体验

阶段 10.1；分支 `feature/stream-output`。本阶段通过一个最终功能 commit
`feat: improve streaming output and terminal rendering` 交付。

## 问题与结果

此前 HTTP 与 CLI 每次输出都带有累计 `text` 和 `delta_text`，直接查看 curl
会反复看到历史文字；把 `text` 追加到界面还会制造重复显示。此处解决传输及
显示重复，模型本身生成重复 token 或持续输出 thinking 是另一类问题。

内部 `StreamOutput` 继续保留全文和替换偏移；对外适配位于
`mango/entrypoints/streaming.py`，默认 HTTP 只发送版本化增量。
`mango/engine/stream.py` 增加合并适配器，不改变调度、采样、KV 管理或模型内核。

## 协议、兼容与迁移

`POST /generate` 继续使用 `prompt`、`sampling`、`stream`。新增：

```json
{"prompt":"请解释 KV Cache。","stream":true,"stream_options":{"format":"delta","interval":4},"sampling":{"max_new_tokens":256,"temperature":0}}
```

| 形式 | 选择 | 字段与行为 |
|---|---|---|
| HTTP 默认 | 省略 stream_options，或 format=delta | v2 NDJSON，含 version=2，不含累计 text |
| HTTP 兼容 | format=legacy | v1 NDJSON，保留之前字段与 JSON 空格布局 |
| CLI 文本 | --stream --stream-format text | 逐步显示正文，结尾一个换行 |
| CLI 增量 | --stream --stream-format jsonl | v2 JSONL，适合脚本和 offset 客户端 |
| CLI 兼容默认 | --stream，或 legacy-jsonl | 保留旧 JSONL 字段，避免旧脚本静默失效 |
| 完整响应 | stream=false | 仍返回完整 JSON，token_ids、text_offset 等语义不变 |

HTTP 响应为 `application/x-ndjson; charset=utf-8`，包含
`X-Mango-Stream-Version: 1/2`。v2 事件保留 request_id、token_ids、token_offset、
delta_text、text_offset、prompt_token_count、status、finished、finish_reason、error。
终态仅一次。旧服务不接受 stream_options；客户端示例 `--legacy` 会省略新参数。

两版本均按以下规则重建：

```python
tokens[event["token_offset"]:] = event["token_ids"]
text = text[:event["text_offset"]] + event["delta_text"]
```

偏移计数单位是 Python Unicode code point；使用 UTF-16 字符串的客户端须先转换
code point 索引。不能把偏移当成 UTF-8 字节数。慢消费者的终态可以是 offset=0
完整快照，必须替换。`StreamAccumulator` 校验版本、请求身份、连续偏移和旧版全文一致性。

不支持的格式、布尔/非整数/非正 interval、未知字段以及非流式请求携带
stream_options 都返回 400；提交请求前验证，不消耗推理名额。

## 发送策略与文本显示

- interval 默认 1；第一条更新立即发送，即使包含 token 但可见文本暂为空。
- 后续积累 interval 个新 token 后发送；最终不足 interval 的尾块立即 flush。
- 文本回写、完整 token 快照立即 flush；合并后的偏移相对上一条已发送事件。
- 空文本可对应特殊 token 或中文未完成字节，token 与终态不能因正文为空而丢失。
- interval=1 直接传递内部事件，兼容旧字段并避免不必要的重建。
- 适配器持续消费内部队列；合并只减少序列化和网络写入，不减少模型步数与完整 decode 次数。
- 背压仍由有界 AsyncStream 队列处理；慢连接只取消自身，其他请求继续运行。

CLI stdout 仅输出选定格式，错误写 stderr，提前退出通过关闭迭代器释放请求。
TTY 文本模式保存起始光标；正常追加，发生回写时回到保存位置并清除后重画。
要求该输出独占终端，且起始位置仍在可恢复屏幕范围内；超长输出滚屏、终端控制字符
不是通用交互式 UI 的完整解决方案。管道不能撤回已写字节，遇到回写明确报错并取消，
需要任意回写的应用使用 JSONL；避免用覆盖文本来伪装为可追加正文。

本阶段未启用 SSE。NDJSON 有 offset，SSE 正文客户端通常只有追加语义；后续标准
接口必须在稳定文本提交之后发送正文，或用明确错误结束，不能追加完整终态快照。
当前 `TextRenderer` 对管道执行同样的追加约束。

客户端 `examples/serving/stream_client.py` 通过标准库 HTTP 读取，支持 v1/v2、
文本/JSONL、断连取消和错误退出。无需启动本地模型即可连接已有服务。

## 对照实现与取舍

阅读 vLLM 提交 `9fbe012bd78bc46471013541e04bb9f0cfc84b80` 的：

- `vllm/entrypoints/openai/chat_completion/serving.py`：以增量文本构建流式输出，
  区分空更新、终态与请求状态。
- `vllm/v1/engine/detokenizer.py`：快速 DecodeStream 与带 prefix/read offset
  的慢速增量解码路径说明稳定前缀需要 tokenizer 专门状态，并非逐 token decode 后拼接。

这里只采用输出适配分离、增量发送和明确终态的设计。没有引入 OpenAI 协议、
reasoning 解析或其增量解码实现。仓库分层沿用 ARCHITECTURE_PLAN.md 的
engine、entrypoints、examples/serving 与 benchmarks/end_to_end 位置。



## 真实 HTTP 对照方法与来源

- 基线：干净 checkout `339cf95c511e6fc0317f160ddefc58e98d2772ec`。
- 候选：PR #12 开发树；测量时实际 HEAD 为初始 Draft commit `ec50ece`，
  working_tree_dirty=true。没有把这次测量虚称为最终 commit 的干净构建；
  下列应用源码 SHA-256 对应最终提交中的相同 mango 源码，文档/测试/报告不参与此摘要。
- 基线应用摘要：`a343ecf9ad5c81ae670494ad45ef69af96c17179c2de1d563049d96e3bd791f8`。
- 候选应用摘要：`fc580922c10c6fb7c28e61bc538e71f6390c6895486a2e9f616fd9ce546935ff`。
- 环境：物理 GPU 2，RTX 4090，Qwen3-0.6B，Python 3.12.16，
  PyTorch 2.13.0+cu130，CUDA 13.0，Transformers 5.22.1，Uvicorn 0.54.0。
  FlashAttention/fast ops/CUDA Graph/async decode 开启；不启用 torch.compile；
  prefix=none、batch 上限 4、context=2048、block=256、32 页、token budget=512。
- 同一 `serving.py` 通过 `--repo` 选择应用源码，分别启动临时端口、单 worker。
  不使用已有 8003 服务作为被测实例，保留该服务。GPU 0/1 不使用。
- 顺序 before-a → after-a → after-b → before-b；after-b 反转协议模式顺序。
  两种提示词实际为 17/296 token；输出 32/256/512 token，greedy 且忽略 EOS。
- 每进程每组先做 1 次 warmup、5 次正式采样；共 300 次正式请求、60 次
  warmup。每个结果格合并两进程的 10 次正式采样，报告中位数；初始化和 warmup
  原始数据保留，未混入稳态。相同输入各模式 token/text SHA-256 全部一致。
- 每个服务还检查 seeded 过滤采样完整 JSON/流式一致、2 个并发客户端以及真实
  socket 提前关闭后的取消与 KV 回收；这些功能检查不进入计时样本。
- TTFT 是真实客户端收到第一个含 token 事件的时间，另有 first_text_ms；
  body_bytes 不含 HTTP 头与 chunked framing；frames 是 NDJSON 事件数，非 TCP 包数。
- 客户端 CPU 使用 process_time；服务器 CPU 使用 getrusage 的 user+system。
  服务器通过仅 benchmark 暴露的 profile 路由读取计数；不向产品增加该路由。
  decode_ms 为实际 _decode 累计墙钟时间，不等同于单独的线程 CPU 时间。
- 8003 的 submitted_requests 在四轮前后均为 8，无外部服务流量；另检查 GPU 2
  只有原有空闲服务和本轮被测进程。其他进程直接使用 GPU 的流量不由该计数检测。

### 默认逐 token 传输：基线与 v2

单位：响应字节 B、TTFT ms、吞吐 tok/s。两者事件数都等于输出 token 数。

| 输入/输出 token | 基线字节 | v2 字节 | 字节减少 | 基线 TPS | v2 TPS | TPS 变化 | 基线/v2 TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17/32 | 9,630 | 6,603 | 31.4% | 380.39 | 382.69 | +0.60% | 23.62/23.24 |
| 17/256 | 223,137 | 53,428 | 76.1% | 493.53 | 493.89 | +0.07% | 24.67/23.78 |
| 17/512 | 770,552 | 106,818 | 86.1% | 502.66 | 502.13 | -0.11% | 24.82/24.27 |
| 296/32 | 9,968 | 6,680 | 33.0% | 372.80 | 375.70 | +0.78% | 24.90/24.23 |
| 296/256 | 227,552 | 53,935 | 76.3% | 487.75 | 487.60 | -0.03% | 25.10/24.70 |
| 296/512 | 761,426 | 107,777 | 85.8% | 496.18 | 495.97 | -0.04% | 25.37/24.84 |

### 合并发送与兼容控制组

下表变化都相对于对应输入/输出的基线默认协议；完整逐项统计、范围和 CPU
结果保存在 summary.json，兼容组也参与逐项输出一致性检查。

| 输入/输出 | 模式 | 事件数 | 响应 B | 字节减少 | TPS | TPS 变化 | TTFT ms | 客户端 CPU ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 17/32 | delta:4 | 9 | 2,103 | 78.2% | 382.95 | +0.67% | 23.14 | 1.03 |
| 17/32 | delta:8 | 5 | 1,320 | 86.3% | 381.76 | +0.36% | 23.38 | 0.73 |
| 17/32 | legacy:1 | 32 | 9,662 | -0.3% | 380.84 | +0.12% | 23.51 | 2.40 |
| 17/256 | delta:4 | 65 | 15,727 | 93.0% | 494.82 | +0.26% | 23.84 | 4.66 |
| 17/256 | delta:8 | 33 | 9,410 | 95.8% | 493.92 | +0.08% | 24.33 | 2.78 |
| 17/256 | legacy:1 | 256 | 223,137 | -0.0% | 494.65 | +0.23% | 23.78 | 16.11 |
| 17/512 | delta:4 | 129 | 31,101 | 96.0% | 502.17 | -0.10% | 24.25 | 9.20 |
| 17/512 | delta:8 | 65 | 18,448 | 97.6% | 502.32 | -0.07% | 24.10 | 4.93 |
| 17/512 | legacy:1 | 512 | 770,552 | -0.0% | 502.54 | -0.02% | 24.21 | 34.90 |
| 296/32 | delta:4 | 9 | 2,140 | 78.5% | 376.67 | +1.04% | 24.03 | 1.13 |
| 296/32 | delta:8 | 5 | 1,353 | 86.4% | 376.55 | +1.00% | 24.11 | 0.93 |
| 296/32 | legacy:1 | 32 | 9,984 | -0.2% | 374.59 | +0.48% | 24.47 | 2.09 |
| 296/256 | delta:4 | 65 | 15,854 | 93.0% | 488.08 | +0.07% | 24.43 | 5.48 |
| 296/256 | delta:8 | 33 | 9,473 | 95.8% | 487.99 | +0.05% | 24.14 | 3.36 |
| 296/256 | legacy:1 | 256 | 227,808 | -0.1% | 488.06 | +0.06% | 24.47 | 17.24 |
| 296/512 | delta:4 | 129 | 31,295 | 95.9% | 495.90 | -0.06% | 24.71 | 13.30 |
| 296/512 | delta:8 | 65 | 18,514 | 97.6% | 495.87 | -0.06% | 24.36 | 4.96 |
| 296/512 | legacy:1 | 512 | 761,938 | -0.1% | 495.68 | -0.10% | 25.11 | 33.85 |

**判读与负结果：**

- 采用 v2，收益明确在响应体：逐 token 比旧格式减少约 31%～86%，输出越长
  越能避免重复全文。紧凑 JSON 与去除累计 text 一同测量，没有拆分二者贡献。
- 采用可选 interval=4/8：512 输出分别为 129/65 事件，较 512 事件减少
  74.8%/87.3%；interval=8 响应体减少约 97.6%。首块不人为等待满 interval。
- 所有候选模式 TPS 变化约 -0.11%～+1.04%，缺乏稳定的模型吞吐提升证据；
  本阶段不改变模型执行，不能把 97.6% 字节减少表述为同等吞吐加速。
- 合并模式客户端 CPU 多数显著下降，但逐 token v2 并非全部下降：17/512
  客户端 CPU 为 54.04 ms，基线 39.63 ms，约上升 36.4%；17/32 也略有上升。
  process_time 包括逐帧 HTTP/JSON 重建，受到读包节奏等因素影响。未采用
  “默认 v2 一定降低客户端 CPU”结论；完整原始结果保留。
- 服务器 CPU 总体接近基线：例如 17/512 基线约 1027 ms，v2 各粒度约
  1028 ms，没有服务器 CPU 整体下降的稳定证据。没有加入额外异步批量网络发送层。
- legacy 控制组 TPS 接近基线。少量字节差来自 request_id 位数增长，事件旧字段
  和 JSON 空格布局保持，非兼容协议改变。
- interval 越大，中间 token 的可见等待越长，最多要等待余下 interval-1 个 token；
  不能仅按带宽选择交互策略。此最小 benchmark 未统计 ITL 分位数或并发服务容量。

## 完整前缀解码：测量与未采用项

真实服务 _decode 累计墙钟约 0.6 ms / 14.5～14.9 ms / 48～50 ms
（32/256/512 输出），每 token 调用一次；合并发送并未减少调用数。
此外使用真实 512 token 生成结果在 CPU 上重放所有前缀，记录 thread_time CPU
与 perf_counter 墙钟，1 次 warmup、10 次正式重放。输入 token/text 摘要与
HTTP 短输入对应样本核对一致；详情见 decode-input.json 与 decode-profile.json。

| 输出 token | 解码次数 | CPU 重放 ms | 墙钟重放 ms | 文本回写次数 | 空文本更新 |
|---|---:|---:|---:|---:|---:|
| 32 | 32 | 0.243 | 0.242 | 0 | 0 |
| 256 | 256 | 10.073 | 10.071 | 0 | 0 |
| 512 | 512 | 38.026 | 38.028 | 0 | 4 |

这是独立 CPU 重放，未混入模型/网络，不能与服务内累计墙钟直接相减来计算收益。
512 输出的成本仍可见，且随输出增长。当前样本未回写不能证明所有 tokenizer
有稳定前缀；测试中的中文未完成字节、任意回写以及终态快照要求仍然存在。
本阶段**未加入增量 tokenizer、固定尾窗口或逐 token decode 后拼接**，原因是尚未
完成适用范围证明、稳定前缀提交与完整生成一致性验证，也未证明其端到端收益。
未把不完整的原型放入运行路径；这一项仅交付 profiling 和后续优化依据。

## 正确性、自审与验收

- 基线 CPU：287 passed / 69 skipped；初始 Draft commit 前执行 make check
  等价的测试/compile 检查及 diff 检查。
- 最终 CPU `make check`：323 passed / 69 skipped（9.42 s），compileall 通过。
- 完整 GPU 通道：381 passed / 1 skipped（122.95 s）；之后增加的 10 个报告
  校验用例已包含在最终 CPU 全套中。GPU 通道测试时与交付 mango 源码摘要相同，
  后续仅增加 benchmark、文档与报告校验用例，没有再改运行代码。
- 新用例覆盖：中文空增量、特殊 token 无正文、tokenless 终态、任意文本回写、
  慢消费者 offset=0 快照、首块与尾块、不同粒度、终态单次、非法格式/参数、
  TTY 重绘、管道拒绝回写及取消、CLI 三种 stdout 格式与 stderr 分离。
- HTTP CPU 测试在 interval=1/4 下阻塞慢连接发送，验证健康请求继续执行，
  慢消费者终态与 KV 回收不受合并影响。原有断连、种子和错误隔离测试均保留。
- 四个真实 HTTP 服务各验证完整 JSON 与所有候选模式的 seeded 生成一致、
  两客户端并发、socket 断连取消。300 个正式样本每次仅一个终态、KV 空闲页回到 32。
- 真实 CLI `text/jsonl/legacy-jsonl`、示例客户端 `text/jsonl/legacy` 六种路径
  均与同参数完整 JSON 的 32 token 输出对齐；文本无 JSON 或日志混入 stdout。
- 报告比较器拒绝源码/环境/负载不一致、外部流量、输出不一致、缺样本、
  warmup 混入、重复终态和 KV 未回收。对应负例单独测试。
- 变更 Python 文件 Ruff、compileall、git diff --check 通过；wheel 构建成功并
  检查新增 streaming 模块和入口包含在包内。

自审重点：内部完整文本没有改变原 API；网络默认没有重复累计字段；兼容路径保持
旧事件结构；合并针对上一条已发送状态计算 offset；完整快照不能被当作追加正文；
首块不因 interval 等待；终态即使 token/text 为空仍发送；所有 early exit 关闭请求；
性能结论严格区分减少传输、CPU 变化和模型吞吐，不隐藏退化样本。

## 使用与复现

先激活虚拟环境，并从仓库根目录运行：

```bash
source /home/antl/hyx/env/mangoinfer/bin/activate
cd /home/antl/hyx/Mango-Infer
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph --async-decode \
  --stream --stream-format text --stream-interval 4 \
  --prompt '请解释 KV Cache。' --max-new-tokens 256
```

HTTP 启动与 curl 用法见根 README；可读客户端用法见 examples/serving/README.md。
已在运行的服务进程需要重新启动才会载入新代码。本次保留原有 8003 进程；
功能和性能验证全部使用临时端口，结束后关闭测试进程。

性能脚本及比较器命令见 benchmarks/end_to_end/README.md。原始数据目录
`benchmarks/reports/pr-0012/` 包含 before-a/b、after-a/b、summary、CLI/client
核对结果、CPU 解码重放输入/结果、验证记录和本机复现脚本。复现脚本保留本轮
绝对路径和临时目录，以便审计；换机器须调整路径。CPU 解码重放：

```bash
PYTHONPATH=. python -m benchmarks.end_to_end.detokenize \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --input benchmarks/reports/pr-0012/decode-input.json \
  --out /tmp/decode-profile.json
```

## 范围与后续

本阶段完成流式传输与终端输出。未改变 chat template、thinking 开关、停止字符串、
OpenAI 接口或 SSE；标准在线接口和消息结构属于 10.2。请求触发的在线日志仍属于
10.3：启动空闲时不输出在线统计，合法生成请求首次触发，清空后收尾并静默。
本阶段没有引入定时在线日志，也没有扩展 Docker 或分布式功能。
