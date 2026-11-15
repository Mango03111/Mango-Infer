# PR #11 — Sampling, streaming and service interfaces

- PR：<https://github.com/Mango03111/Mango-Infer/pull/11>。
- 阶段：10；分支：`feature/streaming-sampling`；目标：`master`。
- 正式基线：`ea07f01b36f5acce7ce78474b97b67addc2556d6`，阶段 9 完成状态，独立干净 checkout。
- 最终 commit：`feat: add sampling and streaming generation`；整个阶段只交付一个 commit。
- 状态：开发、人工自审、正确性与性能验收已完成；全阶段通过一个功能 commit 交付。

## 1. 目标、范围与采用标准

提供统一的采样、同步/异步流式生成和最小 HTTP 服务接口，保持既有单卡调度、Paged KV、前缀共享、抢占、Graph 和编译路径。接口功能按正确性与使用需求采用，不将“新增功能”称为吞吐优化；采样执行中只保留有必要的设备操作，不增加未测量有效的融合原型。

| 计划点 | 原行为 | 最终处理 | 验收与边界 |
|---|---|---|---|
| 统一 SamplingParams | max_new_tokens/temperature 分散传递；Engine 不支持 ignore_eos | 不可变对象，贯通 Request/Worker/Runtime/API/CLI/service | 参数检查、旧关键字兼容与冲突拒绝 |
| greedy/temperature/top-k/top-p/min-p | greedy argmax 或 temperature softmax | 保留全 greedy 批量 argmax，逐请求执行可组合过滤 | 过滤集合与概率、阈值跨越、混合参数隔离 |
| EOS 与长度 | Runtime 支持部分控制，公共入口不完整 | ignore_eos 和最大生成长度统一传播 | EOS 早停、ignore_eos、长度终态 |
| 随机数隔离 | 全局随机数状态 | 可选请求级 seed 和 device Generator | 不消费其他有种子请求的状态；恢复中临时输出不抽样 |
| 同步流式 | 只能 step 或完整 generate | generate_stream 和统一 StreamOutput | token 与完整生成一致，提前 close 取消 |
| 异步提交与取消 | 调用方自行驱动 Engine | 单独 Engine 所有者线程与异步 pump | 事件循环不执行模型、取消/关闭/failure 不悬挂 |
| 服务适配协议 | 只有离线 CLI/API | 最小 ASGI JSON/NDJSON，CLI JSONL | 输入限制、断开取消、慢消费者、生命周期 |
| 性能验证 | 既有 greedy 固定负载 | 干净基线对照，加新接口/采样开销测量 | 不关闭阶段 9 优化，不混淆负载与接口开销 |

## 2. SamplingParams 与兼容契约

公共入口 `from mango.engine import SamplingParams`。对象冻结，参数不会在不同请求间被运行时修改。

| 参数 | 默认 | 含义 |
|---|---:|---|
| max_new_tokens | 16 | 正整数，所有产生的 token（含 EOS）计入上限 |
| temperature | 0.0 | 0 为 greedy；正值用于采样 |
| top_k | 0 | 0 不限制；正值保留最多 k 个最大 logits；超过词表等同不截断 |
| top_p | 1.0 | (0,1]；在前序过滤的归一化分布中保留达到阈值所需的最小前缀 |
| min_p | 0.0 | [0,1]；移除概率小于最高概率乘 min_p 的 token |
| ignore_eos | False | True 仍可产生 EOS token，但不以其结束请求；文本默认隐藏特殊 token |
| seed | None | 可选 [0, 2^63) 整数；独立的当前设备 Generator |

Engine.submit/submit_tokens/generate/generate_stream 接受 `sampling_params`。旧 `max_new_tokens=`/`temperature=` 调用仍可用；若同时传入，值必须与对象相同，否则立即拒绝。Engine 默认长度仍为 16；直接 Runtime.add_request 的旧默认长度 32 也保留。参数对象验证在提交前完成；模型相关的 token 范围、context 和 KV 容量检查在 Worker admission 时完成。已排队但未准入的非法请求以 REJECTED 独立结束。

过滤顺序为 **temperature → top-k → min-p → top-p → multinomial**。top-p 先对已保留的 min-p 概率归一化，保留跨越阈值的 token，至少保留概率最高项。temperature=0 绕过全部概率过滤；top_k=1 等价 argmax，无需随机抽样。top-k 的并列 token 选择不提供额外稳定排序保证。

## 3. 设备采样与随机数语义

### 3.1 实现与开销控制

- 全 greedy batch 沿用一次 `logits.argmax(-1)`，不构造过滤概率、不进行随机抽样，不增加采样 H2D/D2H；未指定 seed 时不创建 Generator。
- 混合 batch 中每行按自己的不可变参数处理；greedy 行仍 argmax，其余行在当前设备做 FP32 softmax、筛选、排序和 multinomial。
- top-k 提前缩小候选向量，top-p 只在 p<1 时排序；min-p 关闭时跳过过滤。没有显式将 logits 或概率向量搬到 CPU，也没有 `.item()` 读取每行过滤结果。
- 温度缩放前先减最大 logits；极小正温度下分母至少取 FP32 最小正规值，避免正值溢出和 0/0。输入 logits 预期来自正常的有限模型输出；不新增每步 GPU→CPU finite 检查。
- 多个随机采样行使用逐请求 device Generator。没有声称已实现单 kernel 的批量 top-p 或 fused sampler；逐行 launch、torch.multinomial 和排序的实际开销在报告中列出。

### 3.2 有种子请求的隔离与恢复

seed 只在请求创建时初始化 Generator；不会修改全局 torch seed。其他请求增加、取消或改变采样策略，不消耗这个 Generator 的状态。没有 seed 的请求沿用设备全局 RNG，不保证并发批次改变后输出不变。

分块 Prefill 和抢占后的历史恢复可能多次执行模型，但尚未达到 prefill_end 的临时 logits 不生成可见输出，也不消费随机数。只有即将产生下一个有效生成 token 时抽样。因此同样 seed 的请求不会因 Prefill token budget 或分块重计算改变随机数序列。

这不承诺跨 CPU/GPU、不同精度、不同 kernel 或近并列 logits 永远产生同一 token。固定配置的本地回归与 benchmark 检查输出一致性。当前异步 GPU lookahead 的调度条件仍只允许 greedy；随机采样请求可使用 AsyncEngine，但不新增有副作用的随机投机 lookahead。

## 4. 同步流式与统一输出协议

`Engine.generate_stream(prompt, ...)` 是同步迭代器，每次 Engine.step 后读取该请求的新 token 或终态。正常结束只发一次终态；取消、拒绝、超时和失败可产生不含新 token 的终态。EngineCore 已退休失败请求后，执行异常转换为流式失败通知，错误信息留在输出中。

| StreamOutput 字段 | 语义 |
|---|---|
| request_id | 请求标识 |
| token_ids / token_offset | 新 token；将已有 token 序列从 offset 开始替换为本次 token_ids |
| text | 当前完整生成文本，作为权威快照 |
| delta_text / text_offset | 将已有文本从 text_offset 开始替换为 delta_text |
| prompt_token_count | 分词后输入长度 |
| status / finished | 与 RequestStatus 一致；终态只通知一次 |
| finish_reason / error | length/eos/cancelled/timeout/rejected/failed，以及错误信息；背压另标 slow_consumer |

tokenizer 禁用 cleanup_tokenization_spaces，完整生成与流式使用相同 decode 选项。流式中暂缓末尾尚未完成 UTF-8 字符的 U+FFFD；终态使用完整 decode 结果。不能假设每个 token 单独 decode 的字符串可以直接连接，或每次 text 都只追加：替换 offset 明确支持 tokenizer 重写前缀、空格及字节补全。调用方也可直接显示 `text`。

```python
from contextlib import closing
from mango.engine import Engine, EngineArgs, SamplingParams

engine = Engine.from_pretrained(EngineArgs(model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0"))
try:
    params = SamplingParams(max_new_tokens=64, temperature=0.8, top_k=20,
                            top_p=0.9, min_p=0.05, seed=17)
    tokens, text = [], ""
    with closing(engine.generate_stream("请解释 KV Cache。", sampling_params=params)) as stream:
        for chunk in stream:
            tokens[chunk.token_offset:] = chunk.token_ids
            text = text[:chunk.text_offset] + chunk.delta_text
            print(chunk.text, chunk.status)
finally:
    engine.close()
```

迭代器暂停时同步调度也暂停；提前停止时应调用 close() 或使用 closing，finally 会取消并回收 KV。此接口不是多线程 Engine；多个并发流应使用 AsyncEngine。终态历史继续按原 max_completed_requests 保留，调用方可 release；持有的 StreamState 不依赖终态历史是否被其他请求淘汰。

## 5. AsyncEngine：单一所有者、取消与背压

### 5.1 执行边界

AsyncEngine 接受 Engine 工厂；from_pretrained 也通过工厂在专用 ThreadPoolExecutor(max_workers=1) 创建模型。所有 submit、step、cancel、文本 decode、metrics 和 close 通过同一线程执行；一个异步 lock 串行化完整操作，HTTP/CLI 处理不直接进入模型线程。pump 在有工作时驱动 Engine，每轮交还事件循环；空闲时等待 Event，不忙轮询。

每个 AsyncStream 有独立、有界 asyncio.Queue。默认最多 128 个活跃流，每流最多 64 个更新；参数必须是正整数。容量不足拒绝新请求，不无限增加内部订阅状态。流结束后从活跃注册表移除；外部仍持有的流和输出由调用方管理，不声称能自动回收用户引用。

### 5.2 取消竞态与终态

- submit 在 device owner 线程上可能已经创建请求，调用方恰好取消 await：等待提交事务取得 ID，取消该请求，再向调用方抛 CancelledError，避免无主请求。
- await GPU 操作取消时先等当前串行操作结束才释放 lock；后续取消仍在 owner 线程处理，遵守原 pending ticket/fence。
- startup 取消后关闭已创建的模型；shutdown 使用 shield 完成 close/通知/线程退出，不因外部取消留下 pump。
- 显式 cancel、AsyncStream.aclose、async generator aclose 和 AsyncEngine.aclose 都走相同取消/终态契约。异步上下文保证退出关闭。
- 执行异常由 EngineCore 退休失败请求，消费者收到 FAILED 终态，不能无限等待下一 token。

### 5.3 慢消费者

pump 从不 await 单个 queue.put。队列满且请求仍活跃时取消该请求，标记 slow_consumer/error，丢弃未读的旧更新，放入自包含终态快照（token_offset/text_offset 从 0 开始）。其他请求继续执行。若生成本身已完成而终态入队时队列满，则保留正常完成状态，用完整终态快照替代旧增量。消费者必须按 offset 重建，不能在快照替换后重复连接 token。

```python
import asyncio
from mango.engine import AsyncEngine, EngineArgs, SamplingParams

async def main():
    args = EngineArgs(model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0",
                      attention_backend="flash", fast_ops=True, cuda_graph=True,
                      max_batch_size=4)
    async with AsyncEngine.from_pretrained(args) as engine:
        stream = await engine.submit("请解释 KV Cache。", sampling_params=SamplingParams(64))
        async with stream:
            async for chunk in stream:
                print(chunk.text)
        # 其他协程可以同时 submit / cancel；同一裸 Engine 不应从其他线程调用。

asyncio.run(main())
```

线程隔离避免同步 GPU/CPU 模型调用占用事件循环，不保证 Python GIL、CPU 竞争、极长单次 Prefill 完全不影响服务延迟。取消在当前串行 Engine 操作结束后生效，不是中断正在运行的 CUDA kernel。

## 6. CLI 与最小 HTTP 服务

### 6.1 CLI

```bash
cd /home/antl/hyx/Mango-Infer
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph --async-decode \
  --prompt '请解释 KV Cache。' --max-new-tokens 32 \
  --temperature 0.8 --top-k 20 --top-p 0.9 --min-p 0.05 --seed 17 --stream
```

--stream 输出逐行 JSON，协议与 StreamOutput 相同并立即 flush，避免终端无损文本追加的歧义。非流式 --json 保留原字段并增加 finish_reason；不传 --stream 保持完整输出行为。参数错误在模型加载前拒绝。

### 6.2 启动服务

```bash
/home/antl/.local/bin/uv pip install --python /home/antl/hyx/env/mangoinfer/bin/python -e '.[serve]'
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.service \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --attention flash --fast-ops --cuda-graph --async-decode \
  --max-batch-size 4 --host 127.0.0.1 --port 8000
```

serve extra 只增加 uvicorn；核心 Engine/ASGI 适配不依赖 Web 框架。也提供 mango-serve entrypoint。使用 lifespan startup/shutdown 创建与关闭模型；单个 server worker 对应一个 Engine，不能把 workers 数量当作共享模型的副本数。

```bash
curl -N http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"请解释 KV Cache。","stream":true,"sampling":{"max_new_tokens":32,"temperature":0.8,"top_k":20,"top_p":0.9,"min_p":0.05,"seed":17}}'
```

POST /generate 接受 prompt、sampling、stream 三个字段；采样参数在请求 body 中指定。stream=true 返回 application/x-ndjson；false 返回单个完整 JSON（token_ids 为完整输出）。GET /health 返回就绪状态，GET /metrics 返回 Engine 指标。未知路径 404，参数错误 400，超过默认 65536-byte body 限制为 413，活跃请求容量拒绝为 503。

断连监视与整个提交/生成/发送过程并发；断连或发送任务取消会关闭 AsyncStream，因此等待 Prefill、正在发送或生成中的连接都不会遗留无主请求。NDJSON 开始后执行失败以终态数据表达，不尝试重新发送 HTTP 状态。完整 JSON 的 token_offset 和 text_offset 均重置为 0，delta_text 为完整 text，不会把最后一条增量误当成独立响应。

Worker 仅把 Runtime.add_request 在添加活跃状态前的 ValueError/TypeError 转换为 RequestValidationError。EngineCore 对该类型以及 KVCapacityError 独立标记 REJECTED 并继续其他请求；实际执行失败仍走原有 fail/fence 清理。超长输入、输出预算超出 context 和非法 token 不应使其他合法连接失败。此项改变了原先“一次非法 admission 导致整批 FAILED”的行为，已有回归已按新隔离契约更新。模型相关拒绝通过统一终态协议返回，而不是冒充成功生成。

此阶段是本地最小服务，不实现 OpenAI 兼容端点、SSE、持久会话、鉴权、跨实例负载均衡或服务端日志平台；这些不属于本阶段性能贡献。网络带宽和生产 tail latency 未由进程内 ASGI benchmark 衡量。

## 7. 正确性与人工审阅

- CPU 完整回归（CUDA 不可见）：**287 passed、69 skipped**。
- GPU 完整回归：**355 passed、1 skipped**；单独跳过项由实际 CUDA Graph 用例覆盖。
- 新增 CPU 回归覆盖参数类型/范围、过滤与经验分布、种子隔离、极小温度、文本 offset、流式/批量一致、EOS、分块与重计算、提交/启动/关闭取消、并发、容量、背压、异常、超时、ASGI 生命周期、断连及非法 admission 隔离。
- 新增五个 GPU 实例：eager/graph/combined 的真实模型 seeded 流式/批量/混合参数、设备概率/种子验证、异步取消与资源回收。
- 真实 localhost HTTP/uvicorn：JSON 与 NDJSON token/text 一致，两个客户端并发完成，提前断开 512-token 请求触发取消，终态无活跃请求、32/32 KV blocks 空闲。
- 独立 CLI 进程：完整 --json 与 --stream JSONL 的 16 tokens/文本一致，终态一次。
- 100 次 AsyncEngine 请求交替 greedy/filtered，各 50 次，seed 固定；每种策略输出 hash 稳定，历史不超过 4、无内部活跃流、每次 KV 8/8 归还。每 10 次采样 allocated 显存均为 1937.68 MiB。
- 变更文件 Ruff、compileall、wheel 构建和新 mango-serve entrypoint 检查通过；具体文件与命令见 validation.json。

| 人工审阅点 | 处理与证据 |
|---|---|
| RNG 与恢复 | 中间 Prefill/recompute 不抽样；不同 token budget 和主动重计算回归 |
| 分词边界 | 完整 decode、末尾未完成字符缓冲、token/text 替换 offset、最终完整快照 |
| 提交取消 | shield 提交事务并取得请求 ID 后取消；测试注入慢提交 |
| 启动与关闭取消 | owner 操作完成后清理模型，shutdown 完成终态通知和线程退出 |
| 跨请求错误 | admission 输入校验转 REJECTED，真正执行失败仍 fence/fail；合法请求继续完成 |
| 背压与网络 | 有界队列、取消单请求、完整终态快照；HTTP sender 阻塞与真实断开测试 |
| 历史清理 | StreamState 持有请求引用避免历史淘汰丢终态，内部活跃注册表终态移除 |
| 性能归因 | 相同 flags 的干净前版本；原始负数和额外交错复测均保留；接口成本独立测量 |

人工自审发现并修复：非流式 JSON 最后一条 delta 的 offset 不应直接沿用；非法 context/token admission 不应使整批连接失败。探索期间旧源码数据不作为最终报告；最终数据统一核对源码指纹。

## 8. 测量设计

### 8.1 上一阶段兼容路径

从 ea07f01 的干净 checkout，用相同 execution.py 文件运行六种模式和 36 种形状，每组 1 次首次试验、1 warmup、5 次稳态。基线和当前都使用 --variant all，保留全部阶段 9 优化；若使用 baseline variant 会错误关闭原有优化，不采用该对照。

模型 Qwen3-0.6B FP16，物理 GPU 2 映射 cuda:0；输入 128/512 tokens，batch 1/4，single/batch/staggered，固定输出 32 greedy tokens，EOS 关闭，64×256-token KV blocks，context 2048，token budget 1024。校验环境、脚本、配置、输出 hash、实际 Prefill/Decode/Graph/lookahead 工作量、计时算术、中位数、终态资源和最终源码指纹。

### 8.2 新接口和过滤采样

streaming.py 在 graph/combined 中分别测 offline、同步 stream、AsyncEngine、进程内 ASGI 四种调用方式，greedy 和 filtered 两套策略，固定同一个经过 chat template 的中文 prompt、32 输出 tokens、ignore_eos、seed17。filtered 配置 temperature=.8/top_k20/top_p.9/min_p.05。每组首次试验和 warmup 排除，五次稳态。

模型加载和初始化不计入稳态；提交、执行、流式解码和消费者处理在计时内。进程内 ASGI 包含请求 JSON/响应 NDJSON 编解码与异步适配，但不包含 TCP、HTTP parser、代理或客户端网络耗时。offline 仅有完成时结果，不伪造其逐 token TTFT。流式 TTFT 是消费者观察到第一个 token 的时间。

新接口均与同模式同策略 offline 的 token/text hash 对照；采样额外开销另以同接口 filtered 相对 greedy 计算，两种策略输出不同，不能解释为相同工作量的模型加速。

### 8.3 复现

```bash
# 在 ea07f01 干净 checkout，execution.py 为从当前仓库复制到仓库外的同一文件
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python /tmp/mango-stage10/execution.py \
  --model /home/antl/llm_model/Qwen3-0.6B --variant all \
  --modes eager flash fast graph compile combined --out /tmp/before-execution.json

# 在当前 checkout，用同一参数生成 /tmp/after-execution.json
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/streaming.py \
  --model /home/antl/llm_model/Qwen3-0.6B --out /tmp/streaming.json

PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/compare_sampling.py \
  --before /tmp/before-execution.json --after /tmp/after-execution.json \
  --interfaces /tmp/streaming.json --out /tmp/comparison.json
```

## 9. 完整性能结果与采用决定

### 9.1 固定 greedy 路径：完整前后对照

各组五次稳态中位数；变化 = 当前/基线 − 1。负数完整保留，不能以新功能为理由隐藏回退。六种模式的输出和实际工作量均一致。

| 模式 / 输入 / batch / 场景 | 基线 tok/s | 当前 tok/s | 变化 |
|---|---:|---:|---:|
| eager / 128 / 1 / single | 26.71 | 26.60 | -0.41% |
| eager / 128 / 4 / batch | 65.25 | 65.74 | +0.75% |
| eager / 128 / 4 / staggered | 56.79 | 57.63 | +1.47% |
| eager / 512 / 1 / single | 26.69 | 26.74 | +0.19% |
| eager / 512 / 4 / batch | 61.16 | 61.55 | +0.63% |
| eager / 512 / 4 / staggered | 57.31 | 57.45 | +0.24% |
| flash / 128 / 1 / single | 33.66 | 33.60 | -0.17% |
| flash / 128 / 4 / batch | 133.89 | 133.50 | -0.29% |
| flash / 128 / 4 / staggered | 102.55 | 102.29 | -0.26% |
| flash / 512 / 1 / single | 33.78 | 33.59 | -0.57% |
| flash / 512 / 4 / batch | 118.89 | 115.62 | -2.75% |
| flash / 512 / 4 / staggered | 102.71 | 102.05 | -0.65% |
| fast / 128 / 1 / single | 54.14 | 54.37 | +0.41% |
| fast / 128 / 4 / batch | 209.83 | 209.54 | -0.14% |
| fast / 128 / 4 / staggered | 161.36 | 161.97 | +0.38% |
| fast / 512 / 1 / single | 54.24 | 54.34 | +0.19% |
| fast / 512 / 4 / batch | 184.16 | 184.56 | +0.22% |
| fast / 512 / 4 / staggered | 162.38 | 162.60 | +0.14% |
| graph / 128 / 1 / single | 368.43 | 370.00 | +0.43% |
| graph / 128 / 4 / batch | 1342.45 | 1342.60 | +0.01% |
| graph / 128 / 4 / staggered | 735.36 | 738.05 | +0.37% |
| graph / 512 / 1 / single | 366.29 | 367.13 | +0.23% |
| graph / 512 / 4 / batch | 857.51 | 859.12 | +0.19% |
| graph / 512 / 4 / staggered | 717.67 | 717.32 | -0.05% |
| compile / 128 / 1 / single | 54.06 | 54.54 | +0.88% |
| compile / 128 / 4 / batch | 210.26 | 209.31 | -0.45% |
| compile / 128 / 4 / staggered | 160.63 | 157.97 | -1.66% |
| compile / 512 / 1 / single | 54.26 | 53.65 | -1.12% |
| compile / 512 / 4 / batch | 181.37 | 180.30 | -0.59% |
| compile / 512 / 4 / staggered | 159.43 | 156.19 | -2.03% |
| combined / 128 / 1 / single | 371.42 | 371.11 | -0.09% |
| combined / 128 / 4 / batch | 1349.83 | 1352.07 | +0.17% |
| combined / 128 / 4 / staggered | 699.70 | 698.89 | -0.12% |
| combined / 512 / 1 / single | 361.79 | 362.43 | +0.18% |
| combined / 512 / 4 / batch | 805.30 | 804.17 | -0.14% |
| combined / 512 / 4 / staggered | 665.91 | 665.17 | -0.11% |

TTFT、TPOT、完成延迟单位 ms，每格为基线 → 当前；每 trial 内对请求取中位数，再对五次 trial 取中位数。不是 p99。

| 模式 / 输入 / batch / 场景 | TTFT | TPOT | 完成延迟 |
|---|---:|---:|---:|
| eager / 128 / 1 / single | 37.13 → 37.26 | 37.44 → 37.61 | 1198.13 → 1203.01 |
| eager / 128 / 4 / batch | 65.77 → 58.56 | 61.18 → 60.92 | 1961.50 → 1947.00 |
| eager / 128 / 4 / staggered | 78.71 → 77.61 | 61.96 → 60.80 | 1983.20 → 1945.98 |
| eager / 512 / 1 / single | 37.48 → 37.32 | 37.47 → 37.41 | 1199.00 → 1196.80 |
| eager / 512 / 4 / batch | 92.05 → 91.73 | 62.62 → 62.21 | 2033.44 → 2020.22 |
| eager / 512 / 4 / staggered | 78.20 → 78.38 | 61.26 → 61.18 | 1960.83 → 1958.87 |
| flash / 128 / 1 / single | 32.45 → 32.63 | 29.63 → 29.67 | 950.74 → 952.39 |
| flash / 128 / 4 / batch | 33.10 → 33.06 | 29.76 → 29.86 | 955.97 → 958.76 |
| flash / 128 / 4 / staggered | 61.51 → 61.72 | 31.60 → 31.68 | 1054.52 → 1043.95 |
| flash / 512 / 1 / single | 32.59 → 32.83 | 29.48 → 29.67 | 947.23 → 952.65 |
| flash / 512 / 4 / batch | 66.17 → 66.39 | 31.18 → 31.85 | 1032.99 → 1063.21 |
| flash / 512 / 4 / staggered | 61.67 → 62.06 | 31.15 → 31.77 | 1038.71 → 1059.13 |
| fast / 128 / 1 / single | 22.04 → 22.02 | 18.35 → 18.28 | 590.99 → 588.57 |
| fast / 128 / 4 / batch | 22.50 → 22.40 | 18.96 → 18.98 | 610.00 → 610.82 |
| fast / 128 / 4 / staggered | 40.26 → 40.44 | 20.24 → 20.14 | 667.80 → 664.86 |
| fast / 512 / 1 / single | 22.19 → 22.16 | 18.32 → 18.28 | 589.90 → 588.82 |
| fast / 512 / 4 / batch | 45.05 → 45.00 | 20.07 → 20.02 | 667.23 → 665.78 |
| fast / 512 / 4 / staggered | 40.70 → 40.69 | 20.06 → 20.02 | 662.61 → 661.38 |
| graph / 128 / 1 / single | 22.10 → 21.87 | 2.08 → 2.08 | 86.84 → 86.47 |
| graph / 128 / 4 / batch | 22.40 → 22.28 | 2.35 → 2.35 | 95.32 → 95.30 |
| graph / 128 / 4 / staggered | 24.00 → 23.91 | 3.42 → 3.41 | 130.04 → 129.65 |
| graph / 512 / 1 / single | 22.18 → 22.05 | 2.10 → 2.10 | 87.34 → 87.14 |
| graph / 512 / 4 / batch | 36.75 → 36.57 | 3.52 → 3.51 | 145.73 → 145.44 |
| graph / 512 / 4 / staggered | 24.28 → 24.32 | 3.53 → 3.52 | 133.63 → 133.58 |
| compile / 128 / 1 / single | 26.07 → 26.00 | 18.26 → 18.08 | 591.88 → 586.72 |
| compile / 128 / 4 / batch | 27.14 → 27.03 | 18.76 → 18.84 | 608.72 → 611.47 |
| compile / 128 / 4 / staggered | 44.27 → 44.41 | 20.05 → 20.15 | 665.90 → 668.93 |
| compile / 512 / 1 / single | 27.97 → 27.89 | 18.12 → 18.34 | 589.68 → 596.39 |
| compile / 512 / 4 / batch | 52.04 → 52.36 | 20.20 → 20.32 | 678.09 → 681.93 |
| compile / 512 / 4 / staggered | 45.95 → 46.26 | 20.09 → 20.35 | 669.20 → 677.13 |
| combined / 128 / 1 / single | 25.91 → 26.05 | 1.94 → 1.94 | 86.14 → 86.21 |
| combined / 128 / 4 / batch | 27.18 → 27.16 | 2.18 → 2.18 | 94.80 → 94.63 |
| combined / 128 / 4 / staggered | 28.92 → 28.98 | 3.45 → 3.45 | 136.01 → 136.08 |
| combined / 512 / 1 / single | 27.72 → 27.57 | 1.96 → 1.96 | 88.43 → 88.27 |
| combined / 512 / 4 / batch | 43.50 → 43.67 | 3.61 → 3.61 | 155.39 → 155.60 |
| combined / 512 / 4 / staggered | 30.59 → 30.65 | 3.62 → 3.63 | 142.87 → 143.13 |

### 9.2 交错补测：避免把测量时段变化直接归因于代码

对 128 输入/batch4/同时到达/32 输出，按 **before → after → after → before** 的实际执行顺序，重测 flash/fast/graph/compile/combined。每次进程每组五次，汇总每个版本十次稳态取中位数，共额外 100 次。基线仍是干净 ea07f01；全部样本保留。该补测不替代上面的完整对照，也不是统计显著性证明。

| 模式 | 基线 tok/s | 当前 tok/s | 变化 |
|---|---:|---:|---:|
| flash | 133.47 | 131.63 | -1.37% |
| fast | 209.65 | 206.11 | -1.69% |
| graph | 1343.46 | 1339.58 | -0.29% |
| compile | 208.56 | 202.97 | -2.68% |
| combined | 1340.68 | 1335.39 | -0.39% |

结论：本阶段主要增加采样和交互能力，不将小幅正变化计为吞吐优化。完整矩阵和交错补测若有回退，均如表保留；共享主机 CPU、事件和线程调度仍可能影响结果，不能仅凭时段差异认定或排除代码开销。

### 9.3 新接口：吞吐、完成延迟和适配开销

每行相对同模式、同策略的 offline。开销为当前完成延迟 / offline 完成延迟 − 1；负值也仅代表本次测量，不自动视为优化。filtered 与 greedy 的生成内容不同。

| 模式 | 接口 | 策略 | tok/s | 完成延迟 ms | 相对 offline 延迟开销 | 流式 TTFT ms |
|---|---|---|---:|---:|---:|---:|
| graph | offline | greedy | 368.08 | 86.94 | +0.00% | — |
| graph | offline | filtered | 345.13 | 92.72 | +0.00% | — |
| graph | stream | greedy | 354.89 | 90.17 | +3.72% | 22.78 |
| graph | stream | filtered | 340.15 | 94.08 | +1.47% | 23.11 |
| graph | async | greedy | 335.93 | 95.26 | +9.57% | 23.14 |
| graph | async | filtered | 316.47 | 101.11 | +9.05% | 23.69 |
| graph | asgi | greedy | 325.38 | 98.35 | +13.12% | 23.53 |
| graph | asgi | filtered | 307.37 | 104.11 | +12.29% | 23.96 |
| combined | offline | greedy | 389.97 | 82.06 | +0.00% | — |
| combined | offline | filtered | 347.70 | 92.03 | +0.00% | — |
| combined | stream | greedy | 372.98 | 85.80 | +4.56% | 25.71 |
| combined | stream | filtered | 329.47 | 97.13 | +5.54% | 25.97 |
| combined | async | greedy | 370.30 | 86.42 | +5.31% | 26.13 |
| combined | async | filtered | 313.30 | 102.14 | +10.98% | 26.48 |
| combined | asgi | greedy | 367.97 | 86.96 | +5.98% | 26.51 |
| combined | asgi | filtered | 304.03 | 105.25 | +14.37% | 26.82 |

### 9.4 过滤采样的额外成本

相同输入与输出长度，内容不同；此处用于估计功能成本，不是相同输出的优化对照。延迟变化 = filtered/greedy − 1。

| 模式 / 接口 | greedy tok/s | filtered tok/s | 延迟变化 |
|---|---:|---:|---:|
| graph / offline | 368.08 | 345.13 | +6.65% |
| graph / stream | 354.89 | 340.15 | +4.33% |
| graph / async | 335.93 | 316.47 | +6.15% |
| graph / asgi | 325.38 | 307.37 | +5.86% |
| combined / offline | 389.97 | 347.70 | +12.16% |
| combined / stream | 372.98 | 329.47 | +13.21% |
| combined / async | 370.30 | 313.30 | +18.19% |
| combined / asgi | 367.97 | 304.03 | +21.03% |

采用决定：保留完整过滤语义、请求级 RNG、流式和异步接口，它们是功能交付；不宣称没有开销。greedy 保留原 argmax；top-p 关闭时不排序，top-k 可限制候选，但本阶段没有将这种必要的过滤实现另计为独立优化收益。

### 9.5 显存与首次成本

兼容路径显存取六种形状的五次稳态 peak allocated 中位数最大值，单位 MiB；不等同 nvidia-smi reserved。cold 为该模式首个 128-token/batch1 trial，包含首次 kernel/compile/Graph 成本；保留磁盘 JIT 缓存。

| 模式 | 基线 peak MiB | 当前 peak MiB | 首组 cold ms 基线 → 当前 |
|---|---:|---:|---:|
| eager | 3551.07 | 3551.07 | 1586.57 → 1555.33 |
| flash | 3550.29 | 3550.29 | 964.50 → 963.54 |
| fast | 3550.04 | 3550.04 | 1291.86 → 1304.57 |
| graph | 3585.46 | 3585.46 | 149.82 → 149.46 |
| compile | 3518.10 | 3518.10 | 10119.25 → 10162.45 |
| combined | 3553.52 | 3553.52 | 9370.22 → 9327.68 |

首次 Graph 记录仍包含两次 warm forward、capture 和第一次 replay，不是纯 capture API 时间。原始文件保留各捕获 batch 的记录，不把首次成本混入稳态。新接口各组也保留 cold 与 peak allocated；此前创建的编译磁盘缓存未清空。

最终执行源码 SHA-256：`a343ecf9ad5c81ae670494ad45ef69af96c17179c2de1d563049d96e3bd791f8`。
固定执行 benchmark SHA-256：`f0e8c758b33fac9d2749b23ec8c081dc31e2fc8f6235b3278e4305eb6abb0596`。
接口 benchmark SHA-256：`a687b86606afbc891828008f9f374039d32c937979fb66da176371cce4c7a8e0`。

原始数据和复现辅助脚本见 [pr-0011](../../../benchmarks/reports/pr-0011/README.md)。主矩阵 440 次与交错补测 100 次，共 **540 次稳态测量**，不包含首次/warmup，也不包含 smoke/百请求生命周期检查。

## 10. 未新增的执行优化与边界

- 没有增加未经测量的 Triton fused sampling、全词表排序缓存或新的 RNG kernel。先建立可验证的过滤语义和请求隔离；过滤/排序耗时按实测报告，不包装为性能加速。
- 没有强行把随机采样接入原 greedy lookahead；避免未提交的随机候选消耗 RNG 以及取消后恢复的不一致。
- 没有把模型调用直接放在 async def 中；单线程 owner 保持 CUDA/Graph/Runtime 所有权。没有增加并发执行同一个 Runtime 的线程池。
- 没有建立无界 token 推送队列；慢消费者用取消策略隔离。完整终态快照和 offset 协议防止旧增量被丢弃后无法恢复。
- 文本 decode 目前每次从完整生成 token 序列解码，正确性优先；长输出可能增加 CPU 开销，本阶段不宣称已实现 tokenizer 专用增量解码优化。

本记录为开发者人工自审与自动验证，不声称获得独立第三方审阅。阶段完成后下一步为阶段 11：单卡 MoE 后端，仍先于多卡、量化和 PD/KV 传输。
