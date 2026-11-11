# PR #7 — CPU scheduling plans and device execution

- PR：https://github.com/Mango03111/Mango-Infer/pull/7
- 分支：`feature/scheduler-planning`；目标：`master`。
- 基线：`ffc95baee540028d0f65f7f0283bb1b7880b1738`，阶段 5。
- 交付：分支整理为一个功能 commit，再以一个 commit 合入主分支；最终 commit 通过 PR #7 索引。

## 问题与结果

原来的 Scheduler 管理请求生命周期，但真正的准入、KV 预算、Decode 批次选择和分块 Prefill 仍在 Runtime 内。修改调度策略需要修改设备执行循环，也无法独立测试调度决策。

本阶段将这些决策移到 CPU 策略，运行链路变为：

```text
Engine.submit / submit_tokens（可指定 priority）
  → EngineCore 注册等待请求
  → Executor.scheduling_snapshot()：不可变 CPU 元数据
  → Scheduler.schedule(snapshot)：不可变 SchedulePlan
  → Executor.execute(plan)
  → Runtime 校验计划、分配物理 KV、提交计算和采样
  → WorkerResult
  → EngineCore 更新输出、状态和终态计数
```

默认策略保留原来的准入和 token 分配语义。混合 Prefill/Decode 表示一个计划可以包含两种执行批次，每批独立提交 kernel；当前没有将两种 Attention 合成同一个 GPU kernel。

## 接口与职责

| 接口或数据结构 | 内容与责任 |
|---|---|
| `SchedulingLimits` | 上下文长度、block 大小、总页面数、最大 batch、token budget |
| `RequestState` | prompt 长度、已缓存 token、已生成 token、已分配页面、输出上限、priority、temperature；无 token tensor |
| `SchedulingSnapshot` | Runtime 身份、状态版本、活跃和等待请求、已预留与空闲页面、pending Decode 请求 ID |
| `Admission` | 请求 ID 和最坏情况所需的 KV 页面预留数 |
| `RequestStep` | 本轮起始缓存位置、计算 token 数、新增物理页面需求和优先级 |
| `ExecutionBatch` | `prefill` 或 `decode`，以及有序的请求步骤 |
| `BlockedRequest` | `kv_capacity`、`batch_capacity`、`token_budget` 等等待原因 |
| `SchedulePlan` | 准入、执行批次、总 token budget、等待原因、pending 回收和异步 Decode 标记 |
| `SchedulingPolicy` | 纯 CPU `schedule(snapshot) -> SchedulePlan` 协议 |
| `Executor` | 注册请求、提供 snapshot、执行 plan、取消、关闭和返回指标 |

所有计划数据结构使用 frozen dataclass 和 tuple，不引入 PyTorch、模型和 tokenizer。单独导入 `mango.control` 不会加载 PyTorch；有独立子进程测试验证这一边界。

Scheduler 保留生命周期队列和有界完成历史，并将计划生成委托给可替换的策略。Runtime 保留物理页面和执行状态，负责 KV 分配/释放、输入张量、模型前向、采样、CUDA Graph、编译和 GPU event 同步。`PagedKVCache.allocated_blocks()` 只读取 CPU 页面计数，用于生成 snapshot。

EngineCore 的请求注册状态与 GPU 准入分别管理：`PREFILLING` 表示已交给执行器，暂时因容量等待的请求也可能处于此状态。实际准入以 plan 和 Runtime snapshot 为准。`KV_READY` 等生命周期转换沿用原语义。

### 默认 FIFO 策略

1. 按等待顺序准入，受最大 batch 和 KV 页面预留限制。
2. 每请求预留 `ceil((prompt_tokens + max_new_tokens) / block_size)`，物理页面按本轮实际需求增长。
3. Decode 优先，每请求一个 token；剩余预算用于分块 Prefill。
4. 预算不足的请求记录等待原因，容量不足的请求留在等待队列；活跃请求完成后再准入。
5. 稳定、纯 greedy Decode batch 可以异步提交。
6. 存在 pending 结果时，由计划明确选择只回收结果，或在回收之前提交下一步 Decode。新请求到达、成员变化和长度边界会阻止提前提交。

`PriorityPolicy` 只改变等待准入顺序：数值越大越优先，同优先级保持 FIFO；已准入的请求不会被抢占。抢占、deadline 和动态显存预算仍属于后续容量管理阶段。

### 校验与失败语义

Runtime 在任何页面分配和 kernel 提交之前校验计划：

- Runtime 身份和状态版本匹配；执行一次后旧计划不可重放。
- 准入 ID 已知且不重复，预留数准确，batch 和 KV 容量不超限。
- 每个请求在一个计划内只计算一次，缓存起始位置正确，token 数和页面需求有效。
- Prefill 不超过 prompt，Decode 只能在 Prefill 完成且存在输入 token 后执行。
- 页面需求与实际空闲量一致，上下文、输出长度和 token budget 不越界。
- pending Decode 必须先处理；提前提交只允许稳定 greedy 成员，顺序必须与 pending token 一致。
- 活跃队列不能静默接受空计划；抛出 `PlanValidationError`，包含无进展及等待原因。

请求加入、取消、退役和执行推进都会更新 Runtime 状态版本。直接调用 `Runtime.execute()` 时，非法计划不会改变请求或分配页面；通过 EngineCore 执行时，计划或策略异常会触发既有失败清理路径，标记请求失败并释放 KV。GPU 事件 fence 保留在 Runtime，确保 EOS 或取消时不会回收仍被提前计算使用的页面。

当前是单控制线程的 snapshot → plan → execute 协议，允许在两次 `step()` 之间提交和取消请求；不是并发线程安全 API。保留 Runtime/Worker 的直接 `step()` 兼容入口，使用同一套默认 CPU 策略，EngineCore 正式链路不调用这些便利入口。

## 使用方式

原有 CLI 和优化参数保持可用。从仓库根目录运行，物理 GPU 2 映射到进程中的 `cuda:0`：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B --device cuda:0 \
  --prompt '请简要解释 KV Cache。' --max-new-tokens 8 --json
```

替换策略时只修改控制面：

```python
from mango.control import PriorityPolicy, Scheduler
from mango.engine import Engine, EngineArgs

engine = Engine.from_pretrained(
    EngineArgs(model="/home/antl/llm_model/Qwen3-0.6B", device="cuda:0"),
    scheduler=Scheduler(policy=PriorityPolicy()),
)
try:
    engine.submit("解释 Prefill。", max_new_tokens=16, priority=0)
    urgent = engine.submit("解释 Decode。", max_new_tokens=16, priority=10)
    engine.run()
    print(engine.output(urgent).text)
finally:
    engine.close()
```

自定义策略实现 `schedule(snapshot)` 即可，可以选择更小的 Prefill chunk、调整准入顺序或减少本轮预算。校验层不强制 FIFO，但会拒绝不符合资源与依赖约束的计划。新旧 CLI 无需为默认策略增加参数。

## 审阅记录

本阶段进行了人工逐项审阅和回归验证，未使用独立审阅 agent。

| 审阅项 | 处理与证据 |
|---|---|
| 调度与执行边界 | 删除 Runtime 内 `_admit` 和批次挑选逻辑；EngineCore 显式调用 Scheduler 后把 plan 交给 Executor |
| 自定义策略安全 | 增加计划校验，覆盖重复请求、错误阶段、位置、预算、页面和无进展；非整数 token 数在准入前拒绝 |
| 旧计划与重放 | Runtime 身份与单调版本保护；真实小模型测试确认请求到达、取消、执行后旧计划被拒绝且无副作用 |
| 异步 Decode | 提前提交条件纳入 CPU 计划；检查异步开关、greedy、成员和输出长度，保留 EOS/取消的 GPU fence |
| 私有状态耦合 | snapshot 通过 KV cache 的公开页面计数接口获取需求；Worker 兼容 step 不读取 Runtime 的私有调度器 |
| 空 Scheduler 注入 | `Engine.from_pretrained(..., scheduler=...)` 使用显式 `is None`，保留空的自定义 Scheduler；单测覆盖 |
| 终态和资源 | 保留并复跑完成去重、100 连续请求、失败、取消、关闭和有界历史测试；容量不足请求完成后正常准入 |
| 性能测试隔离 | 基线在独立只读 checkout 中测量，避免开发期间文件变化使 source hash 与实际加载代码不一致 |

已修复的审阅问题均有相应测试或接口检查。测试覆盖范围和性能限制见下文，不将人工审阅表述为外部独立审查。

## 验证命令

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q

CUDA_VISIBLE_DEVICES=2 MANGO_GPU_TESTS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q --disable-warnings

PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python \
  -m compileall -q mango tests benchmarks

git diff --check
```

GPU 数值测试覆盖 SDPA、FlashAttention、fast ops、CUDA Graph、编译 Prefill 和异步组合路径，与参考模型输出逐 token 比较。新增真实 GPU 测试在 eager、graph 和 combined 下验证动态到达、混合计划、跨 KV 页面 Prefill、pending 回收和取消。

原有 eager、graph 和 async 各 100 次连续请求测试继续验证输出、计数、有界历史、pending ticket 和完整页面回收。

## Benchmark 配置

- 模型：本地 Qwen3-0.6B；设备：物理 GPU 2，RTX 4090。
- 模式：eager、graph、combined，沿用同一 benchmark 脚本与 mode 定义。
- prompt：128 / 512 tokens；batch：1 / 4；每请求 32 个输出 token，greedy，关闭 EOS。
- batch 1 测单请求；batch 4 分别测同时提交和每隔 2 个控制步骤到达。
- 每个 workload 预热一次，测量三次，报告 tokens/s 中位数。
- 设备同步包围请求循环；模型初始化、预热、输出解码/hash 和结果释放不计入吞吐时间。
- 前后计时和计数语义完全一致；错峰场景按相同控制步骤到达，不能视作真实时间负载测试。

```bash
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python benchmarks/end_to_end/engine.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0007/after-engine.json \
  --modes eager graph combined --prompt-lengths 128 512 --batch-sizes 1 4 \
  --output-tokens 32 --warmup 1 --repeats 3
```

基线在独立 checkout `ffc95ba` 中运行相同命令和参数，输出 `before-engine.json`。开发结果记录暂存 revision、dirty 标记及最终测量源码的 `source_sha256`，以源码指纹和 PR 最终提交共同索引，不把 Draft commit 错当成最终实现。

## 验证与性能结果

验证日期：2026-11-11。

- CPU 完整测试：**106 passed，23 skipped**；GPU 用例默认显式 opt-in。
- GPU opt-in 完整测试：**128 passed，1 skipped**；跳过项为由实际 GPU 测试覆盖的可用性占位测试。
- 新增 42 个 CPU 测试实例与 3 个真实 GPU 测试实例；原有测试保持通过。
- 统一 CLI 成功生成 8 tokens，Worker/Runtime 活跃状态清空，KV 全部回收。
- 变更 Python 文件 Ruff、compileall 和 `git diff --check` 通过。
- 18 个 workload、前后各 54 次测量的输出 hash 全部一致；完成计数、Prefill/Decode token 数和优化执行计数相同；终态 KV 页面全部回收。

本机使用 Python 3.12.16、PyTorch 2.13.0+cu130、CUDA 13.0，软件环境与模型路径完整保存在原始 JSON。第三方依赖的弃用提示不影响测试结果。

下表为生成 tokens/s 中位数：

| 模式 | Prompt tokens | Batch | 场景 | 阶段 5 tok/s | 阶段 6 tok/s | 变化 |
|---|---:|---:|---|---:|---:|---:|
| eager | 128 | 1 | single | 27.50 | 27.51 | +0.02% |
| eager | 128 | 4 | batch | 67.31 | 66.84 | -0.70% |
| eager | 128 | 4 | staggered | 59.06 | 58.80 | -0.44% |
| eager | 512 | 1 | single | 27.73 | 27.49 | -0.88% |
| eager | 512 | 4 | batch | 59.32 | 58.80 | -0.88% |
| eager | 512 | 4 | staggered | 55.55 | 55.20 | -0.63% |
| graph | 128 | 1 | single | 288.11 | 284.76 | -1.16% |
| graph | 128 | 4 | batch | 1046.10 | 1033.16 | -1.24% |
| graph | 128 | 4 | staggered | 572.25 | 565.06 | -1.26% |
| graph | 512 | 1 | single | 286.76 | 283.05 | -1.29% |
| graph | 512 | 4 | batch | 508.87 | 505.14 | -0.73% |
| graph | 512 | 4 | staggered | 406.09 | 403.76 | -0.57% |
| combined | 128 | 1 | single | 280.61 | 280.37 | -0.09% |
| combined | 128 | 4 | batch | 1055.04 | 1053.25 | -0.17% |
| combined | 128 | 4 | staggered | 542.07 | 539.99 | -0.38% |
| combined | 512 | 1 | single | 278.58 | 277.25 | -0.48% |
| combined | 512 | 4 | batch | 485.91 | 482.12 | -0.78% |
| combined | 512 | 4 | staggered | 422.81 | 418.87 | -0.93% |

整体测量变化为 **−1.29%～+0.02%**，Graph 约下降 0.57%～1.29%，combined 约下降 0.09%～0.93%。本阶段没有观测到吞吐提升；交付价值在于调度职责独立、策略可替换和执行前校验。三次测量未隔离主机负载与 GPU 时钟影响，不能将全部差异归因于某个函数。TTFT 与逐次延迟见原始 JSON 和 `comparison.json`。


## 原始数据与限制

原始结果存放在 [`benchmarks/reports/pr-0007/`](../../../benchmarks/reports/pr-0007/)：

- `before-engine.json`：冻结基线源码，18 个 workload、每个三次测量。
- `after-engine.json`：调度解耦后完全相同的 workload。
- `comparison.json`：前后吞吐变化、输出 hash 和终态资源检查。
- `cli-smoke.json`：真实模型统一 CLI 输出与终态指标。

这是单卡架构解耦阶段，不宣称增加模型计算速度。默认策略仍采用最坏情况 KV 预留，没有共享前缀、动态显存估算、抢占和重计算。计划对象、CPU snapshot 和校验存在额外主机开销；GPU 元数据与融合执行优化在后续阶段进行。

本阶段没有加入 TP/PP/DP、跨设备 KV 张量传输、PD 分离或光交换接口。
