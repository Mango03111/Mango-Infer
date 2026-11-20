# 阶段 12 分布式性能补充

测试日期为 2026-11-20。测试模型为 `Qwen3-0.6B`，硬件为 RTX 4090。单卡使用物理 GPU2，双卡使用物理 GPU2 和 GPU3。环境为 PyTorch `2.13.0+cu130`、CUDA `13.0`，FlashAttention 和 FlashInfer 已安装。

测试入口为 [`benchmarks/end_to_end/distributed.py`](../../end_to_end/distributed.py)。每次测试单独启动进程，预热 1 次，正式测量 3 次并取吞吐中位数。输入使用固定合成 token，贪心采样并关闭 EOS，输出固定为 32 tokens。测试覆盖 prompt 长度 128 和 512，batch size 1 和 4。

## 启动命令

单卡基线：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. \
  /home/antl/hyx/env/mangoinfer/bin/python \
  benchmarks/end_to_end/distributed.py \
  --model /home/antl/llm_model/Qwen3-0.6B \
  --out benchmarks/reports/pr-0024/raw/single-eager-p128-b1.json \
  --mode eager --prompt-length 128 --output-tokens 32 \
  --batch-size 1 --warmup 1 --repeats 3
```

TP2、PP2 和 DP2 使用同样的命令，通过 `torchrun` 启动两个进程，并分别设置：

```text
TP2  --tensor-parallel-size 2 --pipeline-parallel-size 1 --data-parallel-size 1
PP2  --tensor-parallel-size 1 --pipeline-parallel-size 2 --data-parallel-size 1
DP2  --tensor-parallel-size 1 --pipeline-parallel-size 1 --data-parallel-size 2
```

每种模式对应的优化开关如下：

| 模式 | 配置 |
|---|---|
| eager | SDPA，关闭额外优化 |
| flash | 分页 FlashAttention |
| fast | FlashAttention、FlashInfer 融合算子 |
| graph | fast 加 Decode CUDA Graph |
| compile | fast 加 Prefill `torch.compile` |
| combined | fast、CUDA Graph、编译 Prefill、异步 Decode |

完整原始 JSON 位于 [`raw/`](raw/)。`summary.json` 汇总每个配置的吞吐、输出哈希、Graph replay 和编译计数。

## 吞吐结果

单位为 tokens/s。列顺序为单卡、TP2、PP2、DP2。DP2 是两个独立副本的聚合吞吐，两个副本各处理相同 batch，因此其统计量代表副本组容量，不等同于单请求延迟。

### Prompt 128，batch 1

| 模式 | 单卡 | TP2 | PP2 | DP2 |
|---|---:|---:|---:|---:|
| eager | 26.20 | 22.36 | 26.95 | 51.07 |
| flash | 33.54 | 27.02 | 58.24 | 66.21 |
| fast | 53.31 | 39.30 | 93.35* | 102.49 |
| graph | 351.31 | 285.13 | 389.69* | 700.98 |
| compile | 52.22 | 39.20 | 不可用 | 105.27 |
| combined | 357.13 | 283.14 | 不可用 | 718.41 |

### Prompt 128，batch 4

| 模式 | 单卡 | TP2 | PP2 | DP2 |
|---|---:|---:|---:|---:|
| eager | 62.19 | 57.48 | 64.64 | 128.59 |
| flash | 133.06 | 104.73 | 219.01 | 258.48 |
| fast | 205.91 | 151.07 | 351.69* | 401.70 |
| graph | 1273.93 | 986.94 | 1424.32* | 2613.83 |
| compile | 206.17 | 147.90 | 不可用 | 403.85 |
| combined | 1317.68 | 879.15 | 不可用 | 2607.10 |

### Prompt 512，batch 1

| 模式 | 单卡 | TP2 | PP2 | DP2 |
|---|---:|---:|---:|---:|
| eager | 26.36 | 22.80 | 26.85 | 52.59 |
| flash | 34.61 | 28.45 | 57.25 | 67.98 |
| fast | 53.49 | 38.26 | 88.63* | 104.95 |
| graph | 357.15 | 278.53 | 392.79* | 711.65 |
| compile | 53.41 | 39.29 | 不可用 | 103.12 |
| combined | 359.17 | 236.78 | 不可用 | 716.68 |

### Prompt 512，batch 4

| 模式 | 单卡 | TP2 | PP2 | DP2 |
|---|---:|---:|---:|---:|
| eager | 57.61 | 50.20 | 57.82 | 110.24 |
| flash | 103.87 | 86.11 | 175.93 | 200.32 |
| fast | 163.19 | 118.23 | 277.22* | 323.84 |
| graph | 642.69 | 474.15 | 797.18* | 1259.12 |
| compile | 159.24 | 113.49 | 不可用 | 310.11 |
| combined | 597.52 | 421.44 | 不可用 | 1164.49 |

单卡、TP2、PP2 的 eager 和 flash 输出哈希一致。TP2 的 fast、graph、compile 和 combined 输出也与单卡一致。DP2 两个副本使用同一输入，输出哈希与单卡一致。

带 `*` 的 PP2 fast 和 graph 结果虽然完成生成，但输出 token 哈希与单卡不一致。该问题在 prompt 128 和 512、batch 1 和 4 中均复现，因此这些吞吐数据只能作为性能观察，不能作为正确性通过的结果。

## 失败项和原因

PP2 的 compile 和 combined 在 Prefill 阶段失败。`torch.compile` 将 Pipeline 的 NCCL `send/recv` P2P 操作纳入编译图，当前 PyTorch 配置默认拒绝 `isend/irecv` 编译，错误为：

```text
torch._dynamo.exc.Unsupported: P2P compilation disabled for isend/irecv
Hint: Set TORCHDYNAMO_ENABLE_P2P_COMPILATION=1 to enable.
```

对应日志保存在 [`pp2-compile-p128-b1.log`](pp2-compile-p128-b1.log) 和 [`pp2-compile-p512-b1.log`](pp2-compile-p512-b1.log)。本次没有通过设置环境变量绕过该错误，因为那会改变当前默认兼容性边界，也没有验证 P2P 编译后的数值和稳定性。

运行期间还出现 FlashInfer cubin 版本不匹配提示。当前安装的 `flashinfer` 为 `0.7.2.post1`，已有 cubin 包为 `0.6.13`，因此 FlashInfer 按需下载匹配 kernel。该提示没有阻止测试完成，但会增加首次运行开销。

## 结论

TP2 在 Qwen3-0.6B 这种小模型上仍受 NCCL 集合通信影响，eager 和 flash 吞吐低于单卡。FlashInfer、CUDA Graph 和编译 Prefill 在当前固定形状 benchmark 中带来明显吞吐提升。PP2 的通信路径在 eager 和 flash 下可运行，fast 和 graph 需要先修复输出一致性问题，compile 和 combined 需要将 P2P 通信移出编译图或实现明确的 P2P 编译支持。DP2 当前测量的是两个独立副本的并行容量，服务层还没有跨进程 RPC 和共享端口请求路由，因此不能将该数据解释为完整在线服务吞吐。
