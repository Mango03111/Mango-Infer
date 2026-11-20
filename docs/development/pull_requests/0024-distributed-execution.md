# TP、PP、DP 多卡执行

状态：实现完成，PR #24。

分支：`feature/distributed-execution`

目标是为 Mango-Infer 建立统一的 TP、PP、DP 多卡执行底座。当前机器使用 NVIDIA RTX 4090，因此 CUDA 多卡通信采用 PyTorch `torch.distributed` 的 NCCL 后端。CPU 通信测试使用 Gloo。HCCL 属于 Ascend/NPU 后端，本阶段没有把 HCCL 接入 NVIDIA 执行路径。

## 目录和职责

```text
mango/distributed/
├── config.py              # TP/PP/DP 配置、rank 和环境变量解析
├── topology.py            # rank 坐标、通信组成员和 PP 层范围
├── process_group.py       # WORLD、TP、PP、DP 进程组创建与销毁
├── parallel_state.py      # 对外暴露并行状态入口
├── communication.py       # all-reduce、all-gather、send、recv 等统一封装
├── launcher.py            # torchrun 环境和启动信息描述
├── errors.py              # 分布式执行错误类型
├── backends/
│   └── torch_dist.py      # NCCL/Gloo 初始化和清理
├── tp/
│   ├── mappings.py        # split、gather、reduce 映射
│   ├── linear.py          # ColumnParallelLinear、RowParallelLinear
│   └── transform.py       # Qwen 风格 Attention/MLP 投影替换
├── pp/
│   ├── partition.py       # 不均匀 Transformer 层划分
│   ├── stage.py            # stage 元数据和边界通信
│   └── pipeline.py         # hidden state 前向和回传通信
└── dp/
    ├── router.py           # 确定性请求路由
    ├── replica.py          # 副本活跃请求统计
    └── aggregator.py       # 终态结果聚合
```

后续新增的 `mango/transport/nccl.py` 将专门负责 KV 张量传输。`mango/distributed/backends/nccl.py` 负责 TP、PP、DP 的进程组集合通信，两者职责不同。

## 运行配置

`EngineArgs` 和 CLI 新增以下参数：

```text
--tensor-parallel-size
--pipeline-parallel-size
--data-parallel-size
--distributed-backend {auto,nccl,gloo,hccl}
--master-addr
--master-port
```

并行拓扑满足：

```text
world_size = tensor_parallel_size
           × pipeline_parallel_size
           × data_parallel_size
```

GPU2 和 GPU3 使用以下设备语义：

```bash
CUDA_VISIBLE_DEVICES=2,3 \
  torchrun --standalone --nproc-per-node=2 \
  -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda \
  --tensor-parallel-size 2 \
  --distributed-backend nccl \
  --max-new-tokens 32
```

设置 `CUDA_VISIBLE_DEVICES=2,3` 后，进程内部的 `cuda:0` 对应物理 GPU2，`cuda:1` 对应物理 GPU3。分布式进程会根据 `LOCAL_RANK` 自动选择逻辑设备。

PP 的启动方式如下：

```bash
CUDA_VISIBLE_DEVICES=2,3 \
  torchrun --standalone --nproc-per-node=2 \
  -m mango.entrypoints.cli \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --device cuda \
  --pipeline-parallel-size 2 \
  --distributed-backend nccl \
  --max-new-tokens 32
```

## 实现内容

### TP

Qwen 风格稠密模型的 `q_proj`、`k_proj`、`v_proj`、`gate_proj` 和 `up_proj` 使用列切分。`o_proj` 和 `down_proj` 使用行切分，并在输出处执行 NCCL `all_reduce`。Attention 和 MLP 的维度切分要求被切分维度可以被 TP 大小整除。

Native Qwen3 执行路径会在构造融合投影时收集切分权重，以保持当前 paged KV 和融合执行路径的数值语义。这样可以先验证跨 GPU 的通信边界和输出一致性。当前实现仍保留完整模型副本，权重显存尚未达到最终 TP 的线性缩减效果，阶段 13 之前不把该路径宣称为显存优化方案。

### PP

Transformer 层按照连续区间切分，支持不能被 stage 数整除时的前段多一层策略。每个 stage 执行自己的层区间，stage 之间通过 NCCL point-to-point 传递 hidden state，并沿反向路径返回最终 hidden state。首 stage 执行 embedding，末 stage 参与最终状态计算，最终 hidden state 会在 pipeline group 内广播，保证各 rank 得到一致 logits 和采样结果。

当前每个进程仍加载完整 checkpoint，KV layout 也保留全层布局。该设计优先验证层边界和通信正确性，后续可在不改变 stage 接口的前提下加入按 stage 的权重加载和局部 KV 布局。

### DP

DP 提供稳定的 request ID 路由、轮询路由、副本活跃请求统计和结果聚合接口。路由器不直接依赖 Scheduler，便于后续由 HTTP 服务或外部调度器接入。当前服务入口还没有完成跨进程 RPC 和共享端口的请求转发，因此本阶段只记录 DP 语义和组件正确性，不记录 DP 吞吐提升。

### 生命周期

- 单卡 `tp=1, pp=1, dp=1` 继续使用原有 Engine 路径。
- 多卡进程组由 worker 初始化，关闭 Engine 时销毁进程组。
- NCCL 只在 CUDA 多进程拓扑下启用。
- 未设置完整 `MASTER_ADDR` 和 `MASTER_PORT` 的多卡启动会给出明确错误。
- `hccl` 参数保留为后端扩展位，当前 NVIDIA 环境会明确拒绝初始化。

## 测试

CPU 测试覆盖：

- rank 坐标和 TP/PP/DP 拓扑计算；
- 不均匀 PP 层划分；
- Gloo 两进程 all-reduce 和 all-gather；
- TP Column/Row Parallel Linear 数值一致性；
- PP stage 边界通信；
- DP 路由、副本统计和结果聚合；
- CLI、TOML 和环境变量中的多卡参数。

验证命令：

```bash
PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python \
  -m pytest tests/unit tests/correctness tests/integration/distributed -q
```

验证结果：`383 passed, 1 skipped`。

GPU2/GPU3 使用 Qwen3-0.6B、FP16、32 个输出 token、固定 prompt，单卡结果作为同一轮基线：

| 模式 | 设备 | 中位耗时 | 生成速度 | 输出 token ID |
|---|---|---:|---:|---|
| 单卡 | GPU2 | 1.174 s | 27.26 tok/s | 与多卡完全一致 |
| TP2 | GPU2、GPU3 | 1.435 s | 22.29 tok/s | 与单卡完全一致 |
| PP2 | GPU2、GPU3 | 1.196 s | 26.75 tok/s | 与单卡完全一致 |

该模型规模较小，TP 的集合通信开销高于计算收益。PP 结果接近单卡，但当前实现仍保留完整权重副本。以上数据用于验证当前实现，不代表多卡性能结论。

## 后续接入点

- 按 TP rank 加载局部权重，删除当前 Native 融合路径中的完整权重收集；
- 为 PP stage 加入局部权重加载和局部 KV layout；
- 通过服务层 RPC 将请求路由到 DP replica，并聚合流式结果；
- 在 TP/PP/DP 稳定后接入 FP8/NVFP4 和 MoE Expert Parallel；
- 将 `mango/transport/nccl.py` 的 KV 张量传输与分布式进程组生命周期连接到后续 PD 阶段。

## 性能补充测试

阶段 12 合并后又通过 PR #25 对单卡、TP2、PP2 和 DP2 做了完整优化矩阵测试。测试覆盖 eager、FlashAttention、FlashInfer fast operators、Decode CUDA Graph、Prefill `torch.compile` 和 combined 配置，输入长度覆盖 128 和 512，batch size 覆盖 1 和 4。原始 JSON、失败日志、环境和复现命令见 [`benchmarks/reports/pr-0024/`](../../../benchmarks/reports/pr-0024/)。可复现入口为 [`benchmarks/end_to_end/distributed.py`](../../../benchmarks/end_to_end/distributed.py)。

补充测试确认了以下结果：

- TP2 的所有可运行模式均与单卡输出 token 哈希一致。Qwen3-0.6B 在当前硬件上，TP2 eager 和 flash 受 NCCL 集合通信影响，吞吐低于单卡。fast、graph 和 combined 的吞吐提高，但需要结合固定形状、预热后的测量边界理解。
- PP2 的 eager 和 flash 输出与单卡一致。PP2 fast 和 graph 在 prompt 128/512、batch 1/4 下都出现输出 token 哈希不一致，已在补充报告中标记为正确性失败，相关吞吐不作为通过结论。
- PP2 compile 和 combined 失败于 `torch.compile` 捕获 Pipeline NCCL P2P，PyTorch 报告 `P2P compilation disabled for isend/irecv`。当前没有将这类配置标记为可用。
- DP2 的两个独立副本使用同一 workload，统计的是副本组聚合吞吐。两个副本输出与单卡一致。服务入口尚未完成跨进程 RPC 和共享端口路由，因此该结果不代表在线服务层的完整 DP 吞吐。

该补充测试没有修改 TP、PP、DP 执行实现。PP2 fast/graph 的数值偏差和 PP2 P2P 编译限制将作为后续多卡优化与正确性工作的输入。
