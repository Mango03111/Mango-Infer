# PR #9 — KV capacity management and preemption

- PR：https://github.com/Mango03111/Mango-Infer/pull/9
- 分支：`feature/kv-lifecycle`；目标：`master`。
- 基线：`5de8a4d7de572a4715b69c2f3d179fecc6d8f4a1`。
- 最终提交：`feat: add KV capacity management and preemption`，本阶段只保留一个功能 commit。

## 问题和行为

前缀页面可以共享，但保守调度仍为每个请求预留完整 prompt 加最大输出的全部页面。6 个页面的池可以实际容纳 4 个共享前缀请求，却可能只准入 2 个。另一方面，按实际页面超配准入后，请求生成过程可能继续增长，必须能够回收、抢占和恢复，避免页不足时整批失败。

本阶段保留默认 `kv_policy="reserved"`；新增 `dynamic`，按唯一物理页和本轮实际增长量安排工作。动态策略提供 queue/reject/preempt 三种容量处理方式。抢占保留 CPU 中的原始输入和已经输出的 token，释放该请求的页面引用，恢复时重新 Prefill 原始输入，再逐 token 强制回放已输出历史，避免重复输出旧 token。

## 配置与容量估算

| 配置 | 默认值 | 含义 |
|---|---|---|
| `num_blocks` / `--num-blocks` | 32 | 正整数固定池；Python `None` / CLI `auto` 自动估算 |
| `gpu_memory_utilization` | 0.9 | 自动模式的进程显存目标占设备总量的比例 |
| `memory_reserve_mb` | 512 | 自动模式留给临时激活、运行 workspace 的显存；启用 Graph 再增加 256 MiB |
| `kv_policy` | reserved | reserved 保守预留；dynamic 按实际页面管理 |
| `capacity_action` | preempt | 仅 dynamic 生效，支持 queue/reject/preempt |
| `max_wait_seconds` | None | 所有排队轮次累计的最大等待时间 |
| `request_timeout_seconds` | None | 从请求提交起计算的全生命周期时限 |

自动容量在模型及本地融合投影权重副本创建之后，读取 `cuda.mem_get_info` 和本进程 allocated bytes：

```text
KV budget = max(0, min(device free,
                       device total × utilization − process allocated)
                   − workspace/graph reserve)
num_blocks = floor(KV budget / bytes_per_block)
bytes_per_block = 2 × layers × kv_heads × head_dim × block_size × dtype_bytes
```

当前进程 allocated 已包含加载权重和本地副本，不重复扣减 model bytes。`model_parameter_bytes` 统计 Native 模型实际参数，包含投影副本；共享参数按对象去重。显存比例针对整个进程，不能理解为“KV 独占显存比例”。固定 block 数优先，不按比例覆盖；CPU 要显式指定 block 数。reserve 是预算扣减而非额外申请的 GPU 张量，固定池不受显存比例保护。

该估算使用显式 headroom，不是所有 workload 的执行峰值 profiler。其他进程增长、较大的激活、编译 workspace 或 Graph private pool 仍可能导致 CUDA OOM；可降低比例或增大 reserve。设备空闲量也会限制预算，避免将别的进程已占用显存算入自身可用空间。

## 调度和页面生命周期

| 路径 | 行为 |
|---|---|
| reserved | 保持原有最坏情况预留和 FIFO/可替换 PriorityPolicy |
| dynamic/preempt | 实际分配、按优先级安排；同优先级已活跃请求优先，新等待请求不抢占同优先级活跃请求；活跃请求增长时可抢占尚未选中的低/同优先级请求 |
| dynamic/queue | 共享页面去重后仍为剩余最大增长留足预算，等待其他请求结束，不抢占 |
| dynamic/reject | 同 queue 的安全预算；无容量或 batch 槽位的等待请求返回 rejected，不影响其他请求 |
| 单请求超过总池容量 | Engine 将该请求单独标记 rejected，保留明确错误；直接 Runtime 调用抛出 KVCapacityError |
| 缓存页 | 仍遵循引用计数，未引用冷页按原淘汰策略回收；共享活跃页不能因一个请求被抢占而释放 |
| 页增长受限 | 优先缩小 Prefill chunk；即使最小一步也放不下时才抢占其他请求 |

`RequestState` 携带物理 page IDs、原始 prompt 长度、恢复 Prefill 终点和超时状态；`SchedulePlan` 增加 `preemptions` 和 `terminations`。Snapshot 不包含不断变化的原始时间值，只包含截止条件是否已满足，保持同一 snapshot 的计划生成确定性。

计划校验在执行前检查：版本、抢占对象、动作权限、重复终止、已过期条件、准入引用、token/page 预算，以及共享页释放的唯一数量。被抢占请求不能在同一个计划中执行。只有即将失去最后一个引用的页面可以算作释放容量，避免共享页重复计数。

### 恢复与异步 Decode

1. 抢占前，已经提交的 pending Decode 先完成 GPU fence 和 token 消费；有 pending 时先 fence，过期终态可在 fence 后、消费 token 前处理，避免最后一个 token 覆盖已经到期的 deadline。
2. 保留 `prompt_ids` 和 `generated_ids`，记录已计算位置；释放该请求的页面引用，重新排队。
3. 恢复时可复用仍存在的完整 prompt 前缀，先 Prefill 原始输入，再用 Decode 对已输出历史逐 token 重建 KV；不会把整段输出历史拼进 Prefill。
4. 回放使用保存的历史 token 作为强制输入，中间位置不向调用者发送旧 token，达到恢复终点才继续采样并发送新 token；历史回放禁用异步预测输入。
5. 稳定成员、无等待、无过期且下一步页增长能满足预算时，动态模式保留异步 Decode lookahead；容量边界先 resolve，再重新调度。

本次 GPU 正确性负载和正式 benchmark 对应组已验证 greedy token 序列一致；性能比较通过统一脚本和资源检查。另有专门的 FP16 近并列 logits 测试：既有整段/增量计算的 token 198 与 27 的 logit 差距只有约 0～0.008，改变 batch、注意力后端或重计算形状就可能改变 argmax。因此不承诺任意低精度输入的跨批次逐 token 完全重现；FP32 小模型验证逻辑一致性，真实模型数值测试验证容差。压力 benchmark 使用独立且稳定的合成前缀，避免将该近并列案例当作性能输出一致性的普遍证明。温度采样仍有效，但恢复和 batch 变化会改变随机数消费，不承诺 stochastic 路径逐 token 重现。此阶段采用重计算，没有 CPU/NVMe swap，也没有跨设备 KV 传输。

### 超时和终态

`Engine.submit()` / `submit_tokens()` 支持 `deadline` 与 `max_wait_seconds`。deadline 是本进程 `time.perf_counter()` 时间轴上的绝对秒数；全局 timeout 换算为同一时间轴，取更早的 deadline。每次准入累计等待时间；被抢占重新排队也算在总等待内。请求活跃时 max-wait 不继续增长，deadline 始终生效。

超时和拒绝有独立终态 `timed_out` / `rejected`，保留原因，并且只计数一次。CLI JSON 的 `error` 字段和 `engine.get_request(id).error` 保留原因。它们与执行失败区分；单个超时/拒绝不让其他请求失败。取消、失败、超时、关闭均沿用 fence 和统一引用释放。pending 最后一个输出 token 与 deadline 同时出现时，先 fence 再按已过期的终态处理，不将其误计为正常完成。

超时是合作式的：在下一次调度边界处理，不中断正在执行的 CUDA kernel、Graph capture 或 compile。旧计划/非法空计划仍会明确报错，避免静默循环。

## 指标

| 指标 | 含义 |
|---|---|
| `kv_total_blocks` / `kv_capacity_bytes` | 固定池容量 |
| `kv_budget_bytes` / `kv_memory_reserve_bytes` | 容量估算预算及预留 |
| `model_parameter_bytes` / `kv_auto_capacity` | 模型参数字节与是否自动估算 |
| `kv_active_blocks` / `kv_usage_ratio` | 活跃请求引用的唯一物理页及其比例 |
| `kv_resident_usage_ratio` | 活跃页与冷缓存页合计占比 |
| `kv_high_water_blocks` | Runtime 生命周期的活跃唯一页面高水位 |
| `kv_released_references` | 请求终态/抢占释放的页面引用数量，包含不同请求对同一页的引用 |
| `preemptions` / `resumed_requests` | 抢占次数与重新准入次数 |
| `recomputed_tokens` | 抢占前已经计算、恢复时再次计算的 token 数 |
| `recompute_cache_hit_tokens` | 恢复时从缓存找回、且此前已经计算过的位置数量；与真正重算分开 |
| `queue_wait_seconds` / `max_queue_wait_seconds` | 所有请求等待累计值、单个请求累计等待的最大值 |
| `waiting_requests` | 当前 Runtime 排队数 |
| `timed_out_requests` / `rejected_requests` | 对应终态计数，Engine 包括准入前的单请求容量拒绝 |

动态模式的 `kv_reserved_blocks` 表示活跃唯一物理页数；reserved 模式仍是最坏情况预留。两者请求结束后都为零。`prefix_queries` 计实际准入次数，包含抢占后的重新准入，分母 token 数同步累加；`recompute_cache_hit_tokens` 单独标出原先已经计算过的恢复命中，避免将它再次计为原请求的新收益。因此 cache hit ratio 在恢复场景也是按准入计算，不是独立用户请求数。

## 启动和使用

```bash
cd /home/antl/hyx/Mango-Infer
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --num-blocks auto --gpu-memory-utilization 0.5 --memory-reserve-mb 512 \
  --kv-policy dynamic --capacity-action preempt --prefix-backend hash \
  --attention flash --cuda-graph --request-timeout-seconds 60 \
  --prompt '请解释 KV Cache。' --max-new-tokens 32 --json
```

相同 GPU 可见性设置下运行下面的 Python 代码。使用固定小池方便测试容量压力：

```python
import time
from mango.engine import Engine, EngineArgs

engine = Engine.from_pretrained(EngineArgs(
    model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0",
    max_batch_size=1, num_blocks=6, kv_policy="dynamic",
    capacity_action="preempt", prefix_backend="hash",
))
try:
    low = engine.submit("请详细解释 Prefill。", max_new_tokens=64)
    engine.step()
    high = engine.submit("请简要解释 Decode。", max_new_tokens=16, priority=10,
                         deadline=time.perf_counter() + 30, max_wait_seconds=10)
    engine.run()
    for name in (low, high):
        print(engine.get_request(name).status, engine.output(name).text)
    print(engine.metrics)
finally:
    engine.close()
```

动态模式使用请求 priority 进行调度，无需单独替换默认 policy；reserved 模式自定义 PriorityPolicy 的接口继续可用。持续的高优先级流量可以延迟低优先级请求；本阶段没有优先级 aging，可用 deadline/max-wait 限制等待。

## 审阅和验证

由开发执行者逐项自审并运行回归测试，未使用独立审阅 agent。

| 审阅项 | 验证 |
|---|---|
| 自动估算忽略模型副本 | 将估算移动到 Native 投影副本创建之后；真实 CUDA 测试验证参数量及额外 Graph reserve |
| 共享页重复计数或提前释放 | 物理 page IDs 集合预算；共享前缀并发、冷页回收与引用检查 |
| 抢占后重复输出 | 保留输出历史并重建 KV；小 block、真实 256-token 跨页增长及 513-token 恢复输入比较完整输出 |
| FP16 近并列 logits | 保留全段/增量计算数值容差测试；恢复原始 prompt 后逐 token 回放历史，禁止异步预测历史；明确不作任意输入逐位一致保证 |
| 重计算走入错误 Decode 位置 | 区分 original prompt 与恢复 Prefill 终点，保留总输出上限 |
| 生成过程中页面耗尽 | 在每步预算实际增长，缩小 chunk 或回收；多轮压力和不同 token budget 验证有界进度 |
| 同优先级等待请求导致 Prefill 抖动 | 性能测量发现反复挤出部分 Prefill；禁止同优先级等待请求抢占活跃请求，加入零抢占及有界步骤回归 |
| 异步回收竞态 | pending 时先 resolve/fence；真实 GPU 覆盖抢占、超时、clear、取消 |
| 拒绝一个大请求导致全部失败 | 单独的 KVCapacityError，Engine 隔离处理；正常请求仍完成 |
| 超时重复计数和历史增长 | 专用终态、既有有界历史和释放路径；等待与活跃超时分别验证 |
| 非法抢占/终止计划 | 在变更页面前拒绝未知/重复对象、未过期 timeout 和 replay |
| benchmark 伪收益 | 同脚本基线、输出 hash、完成数、实际工作量、资源、计时与中位数复核 |

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q --disable-warnings
CUDA_VISIBLE_DEVICES=2 MANGO_GPU_TESTS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q --disable-warnings
PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python -m compileall -q mango tests benchmarks
git diff --check
```

## 性能对比方法

模型 Qwen3-0.6B，物理 GPU 2 RTX 4090，shared/priority 使用 513-token 输入，pressure 使用 256-token 输入，每请求 32 输出 token、batch 上限 4、token budget 1024、context 2048、block size 256，greedy 并关闭 EOS。

- 基线为阶段 7 独立干净 checkout；同一 benchmark 文件兼容旧配置，不改动基线推理代码。
- 阶段 8 同时测 reserved 与 dynamic/preempt，区分功能收益与同轮基础开销。
- graph/combined；固定 5/6/32 KV blocks；none/hash 后端。
- shared：计时外建立相同前缀缓存，然后 4 个相同请求。
- pressure：4 个不同的 256-token 前缀同时提交，Prefill 后 Decode 跨越 block 边界，5/6 页配置触发动态抢占与重计算。
- priority：低优先级请求先运行一步，再提交 3 个高优先级请求。
- 每组预热 1 次、测量 3 次；各轮先清空缓存，初始化/种子请求/解码/hash/结果释放不计入同步计时。合成 token IDs 走公共 Engine 接口，不包含 tokenizer/模板耗时。
- 实际工作量校验：`Prefill + Decode + saved_prefill − recomputed − recompute_cache_hit = 原始输入总量 + 正常 Decode 总量`，区分恢复命中和真正重复计算。
- 记录吞吐、逐请求 TTFT、完成延迟、生成 token 间隔均值（mean TPOT）、高优先级 TTFT、等待总量、抢占和重计算量，以及页面终态与 GPU tensor 峰值。
- 每组只有 4 个请求和 3 次测量，因此报告最慢请求完成延迟，不将它包装成可靠 p99。
- 最大活跃数和页高水位是对应 Runtime 的生命周期指标；原始 JSON 保留该定义。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/capacity.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0009/after-capacity.json \
  --policies reserved dynamic --modes graph combined --blocks 5 6 32 \
  --backends none hash --warmup 1 --repeats 3
```

在基线 checkout 调用同一个脚本并设置 `--policies reserved`，保存 before-capacity.json。运行复核：

```bash
/home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/compare_capacity.py \
  --before benchmarks/reports/pr-0009/before-capacity.json \
  --after benchmarks/reports/pr-0009/after-capacity.json \
  --out benchmarks/reports/pr-0009/comparison.json
```

## 验证和性能结果

2026-11-13：在资源空闲后恢复并完成全部基线与优化后性能测试。此前暂停期间产生的旧数据未用于结论。

验证日期：2026-11-13。

- CPU 完整回归：**230 passed、55 skipped**。
- GPU opt-in 完整回归：**284 passed、1 skipped**；唯一跳过项由真实 GPU 用例覆盖。
- 新增 53 个 CPU 测试实例和 14 个真实 GPU 测试实例，包括重计算历史回放、同优先级防抖动、恢复缓存计数和 FP16 近并列 logits。
- CLI 自动容量 + Graph、单请求容量拒绝、超时真实模型 smoke 均通过；终态原因保留在 JSON，资源回收正确。
- 变更 Python 文件 Ruff、compileall、git diff --check 通过。
- 基线 **36** 组，新版 **72** 组，共 **324 次测量**；对应输出 hash、计算工作量、计时和资源检查全部通过。
- Python 3.12.16、PyTorch 2.13.0+cu130、CUDA 13.0；环境和源码指纹保留于原始 JSON。

### 吞吐对比

单位 tok/s，三次测量中位数；变化相对阶段 7。新版 reserved 是同轮兼容路径，用于分辨动态策略的影响。

| 模式 | KV blocks | 后端 | 负载 | 阶段 7 | 新版 reserved | 新版 dynamic | 相对基线 |
|---|---:|---|---|---:|---:|---:|---:|
| graph | 5 | none | shared | 274.11 | 277.44 | 261.61 | -4.56% |
| graph | 5 | none | pressure | 526.72 | 522.52 | 497.58 | -5.53% |
| graph | 5 | none | priority | 279.96 | 278.17 | 247.06 | -11.75% |
| graph | 5 | hash | shared | 267.42 | 266.09 | 516.58 | +93.17% |
| graph | 5 | hash | pressure | 521.10 | 522.12 | 511.20 | -1.90% |
| graph | 5 | hash | priority | 269.53 | 270.20 | 243.00 | -9.85% |
| graph | 6 | none | shared | 408.76 | 407.89 | 407.19 | -0.38% |
| graph | 6 | none | pressure | 535.41 | 534.35 | 530.44 | -0.93% |
| graph | 6 | none | priority | 409.56 | 408.50 | 372.34 | -9.09% |
| graph | 6 | hash | shared | 496.50 | 494.76 | 983.11 | +98.01% |
| graph | 6 | hash | pressure | 532.42 | 529.59 | 532.23 | -0.03% |
| graph | 6 | hash | priority | 402.00 | 403.15 | 368.95 | -8.22% |
| graph | 32 | none | shared | 665.61 | 664.26 | 658.78 | -1.02% |
| graph | 32 | none | pressure | 1013.20 | 1011.71 | 1000.74 | -1.23% |
| graph | 32 | none | priority | 656.95 | 660.25 | 665.37 | +1.28% |
| graph | 32 | hash | shared | 983.90 | 984.72 | 980.12 | -0.38% |
| graph | 32 | hash | pressure | 1008.70 | 1009.94 | 1000.69 | -0.79% |
| graph | 32 | hash | priority | 656.08 | 652.93 | 664.08 | +1.22% |
| combined | 5 | none | shared | 273.52 | 277.92 | 254.19 | -7.07% |
| combined | 5 | none | pressure | 502.81 | 514.12 | 506.03 | +0.64% |
| combined | 5 | none | priority | 273.04 | 275.42 | 236.48 | -13.39% |
| combined | 5 | hash | shared | 263.91 | 266.63 | 510.96 | +93.61% |
| combined | 5 | hash | pressure | 502.40 | 513.68 | 506.55 | +0.83% |
| combined | 5 | hash | priority | 264.08 | 267.87 | 235.58 | -10.79% |
| combined | 6 | none | shared | 392.94 | 396.11 | 400.21 | +1.85% |
| combined | 6 | none | pressure | 501.98 | 527.11 | 523.66 | +4.32% |
| combined | 6 | none | priority | 394.53 | 404.92 | 365.48 | -7.36% |
| combined | 6 | hash | shared | 464.61 | 484.12 | 984.78 | +111.96% |
| combined | 6 | hash | pressure | 498.50 | 528.02 | 520.30 | +4.37% |
| combined | 6 | hash | priority | 389.77 | 399.47 | 360.19 | -7.59% |
| combined | 32 | none | shared | 592.34 | 637.78 | 601.21 | +1.50% |
| combined | 32 | none | pressure | 959.06 | 1006.41 | 1008.57 | +5.16% |
| combined | 32 | none | priority | 604.05 | 635.74 | 625.51 | +3.55% |
| combined | 32 | hash | shared | 904.44 | 981.56 | 982.28 | +8.61% |
| combined | 32 | hash | pressure | 981.29 | 1002.88 | 1001.65 | +2.07% |
| combined | 32 | hash | priority | 595.28 | 633.18 | 617.61 | +3.75% |

### 优先级到达的响应和完成延迟

TTFT 为三个高优先级请求的中位数；最慢完成时间为每轮全部四个请求（含低优先级请求）的最大值，再取三轮中位数。单位 ms，不是 p99。

| 模式 | KV blocks | 后端 | 高优 TTFT 前 | 高优 TTFT 后 | 最慢完成前 | 最慢完成后 | 抢占次数 | 重算 tokens |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| graph | 5 | none | 229.54 | 174.90 | 426.83 | 518.07 | 1 | 513 |
| graph | 5 | hash | 241.10 | 180.21 | 441.34 | 526.73 | 1 | 513 |
| graph | 6 | none | 157.12 | 62.43 | 282.39 | 343.75 | 1 | 513 |
| graph | 6 | hash | 161.54 | 62.46 | 287.55 | 346.91 | 1 | 513 |
| graph | 32 | none | 66.47 | 62.64 | 188.65 | 189.27 | 0 | 0 |
| graph | 32 | hash | 66.04 | 62.75 | 188.91 | 189.62 | 0 | 0 |
| combined | 5 | none | 236.39 | 184.67 | 435.06 | 541.23 | 1 | 513 |
| combined | 5 | hash | 247.37 | 189.86 | 448.46 | 543.32 | 1 | 513 |
| combined | 6 | none | 165.09 | 68.49 | 290.89 | 350.20 | 1 | 513 |
| combined | 6 | hash | 168.48 | 68.94 | 294.37 | 355.35 | 1 | 513 |
| combined | 32 | none | 81.58 | 72.39 | 205.68 | 201.51 | 0 | 0 |
| combined | 32 | hash | 86.55 | 72.76 | 208.77 | 204.11 | 0 | 0 |

### 容量压力下的等待与计算开销

queue wait 是一轮全部请求、包括重新排队的等待秒数总和，再取三轮中位数；不是单请求平均值。

| 模式 | KV blocks | 后端 | 等待总秒数前 | 等待总秒数后 | 抢占次数 | 重算 tokens | Prefill 前 | Prefill 后 | 平均 TPOT 前/后 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| graph | 5 | none | 0.0000 | 0.1000 | 1 | 256 | 1024 | 1280 | 2.98 / 5.04 |
| graph | 5 | hash | 0.0000 | 0.0998 | 1 | 256 | 1024 | 1280 | 2.98 / 5.04 |
| graph | 6 | none | 0.0000 | 0.1018 | 1 | 256 | 1024 | 1280 | 2.97 / 4.04 |
| graph | 6 | hash | 0.0000 | 0.1020 | 1 | 256 | 1024 | 1280 | 2.97 / 4.04 |
| graph | 32 | none | 0.0000 | 0.0053 | 0 | 0 | 1024 | 1024 | 3.09 / 3.16 |
| graph | 32 | hash | 0.0000 | 0.0053 | 0 | 0 | 1024 | 1024 | 3.11 / 3.16 |
| combined | 5 | none | 0.0000 | 0.0998 | 1 | 256 | 1024 | 1280 | 2.93 / 5.01 |
| combined | 5 | hash | 0.0000 | 0.0999 | 1 | 256 | 1024 | 1280 | 2.93 / 5.02 |
| combined | 6 | none | 0.0000 | 0.1019 | 1 | 256 | 1024 | 1280 | 3.03 / 4.02 |
| combined | 6 | hash | 0.0000 | 0.1021 | 1 | 256 | 1024 | 1280 | 2.96 / 4.03 |
| combined | 32 | none | 0.0000 | 0.0053 | 0 | 0 | 1024 | 1024 | 2.99 / 2.99 |
| combined | 32 | hash | 0.0000 | 0.0053 | 0 | 0 | 1024 | 1024 | 2.98 / 2.99 |

### 结果解读

- **共享容量收益**：6 页、Hash、shared 场景，Graph 从 **496.50 → 983.11 tok/s**（+98.01%），combined 从 **464.61 → 984.78 tok/s**（+111.96%）。512-token 公共前缀占 2 页，四个私有尾页占 4 页，共 6 页；保守模式只能按每请求 3 页准入两个请求，动态模式可同时准入四个。
- **优先级权衡**：6 页、none、Graph，三个高优先级请求的 TTFT 中位数从 **157.12 → 62.43 ms**，对应总吞吐 **409.56 → 372.34 tok/s**，最慢完成 **282.39 → 343.75 ms**。优先响应可能牺牲整体吞吐和低优先级延迟。
- **真正的页增长压力**：5 页、none、Graph，256-token prompt 的 Decode 需要增加页面，产生中位 **1 次抢占、256 个重算 tokens**；吞吐 **526.72 → 497.58 tok/s**。这与短 prompt 的正常 Decode 计算区分记录，没有省略重计算开销。
- **充足容量**：32 页时，dynamic 相对同轮 reserved 的变化为 **-5.73%～+1.71%**；没有容量压力时，不应期待 KV 调度本身普遍提升算子吞吐。
- **兼容路径开销与环境差异**：新版 reserved 相对基线所有负载的变化为 **-0.80%～+8.53%**。三次测量没有完全隔离主机负载或 GPU 时钟，需结合同轮 reserved、实际重算量和等待时间判断收益。
- 完整输出一致性仅针对本次确定的负载；低精度近并列 logits 的限制仍适用。Hash 的恢复命中和真实重计算分别计数，所有输出长度、工作量恒等式和最终页面资源检查均通过。


## 原始数据与边界

正式原始结果存放在 [`benchmarks/reports/pr-0009/`](../../../benchmarks/reports/pr-0009/)，包括 before/after-capacity.json、comparison.json、CLI 自动容量输出和拒绝/超时 smoke 日志。after JSON 保留测量时的 Git revision 与工作区状态；已核对最终 `mango/` Python 源码指纹和 benchmark 文件指纹。

此阶段主要改善容量利用和压力下的可运行性。抢占会增加 Prefill，优先处理高优先级请求也可能降低总吞吐或推迟低优先级完成。没有保证所有负载都加速；没有实现 swap、aging、跨进程缓存或传输。GPU 元数据/融合算子优化在下一阶段；MoE 和最终 PD/KV 网络调度仍按路线图顺序。
