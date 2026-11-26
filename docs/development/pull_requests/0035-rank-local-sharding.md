# PR #35 · TP/PP 权重和 KV 分片

阶段 2.3，关联 [Issue #26](https://github.com/Mango03111/Mango-Infer/issues/26)。

稠密 Qwen3 的各 rank 直接从 safetensors 读取本地权重。PP 首段仅保留词嵌入及本段层，末段保留本段层、最终归一化与输出头。TP 按输出维度切分 Q/K/V、Gate/Up 和词表，按输入维度切分 O/Down。运行时在 O/Down 的局部计算后归约结果，并在末段聚合 logits。末段只采样一次，各 rank 接收同一个 token 并推进本地请求状态。MoE 和非 safetensors checkpoint 沿用原加载路径。

KV 形状使用本地层数和 KV head 数。输入 block ID 在一个 TP×PP 副本内保持一致。自动配置时，每个 rank 先根据本地模型占用与余量估算页数，然后通过 TP 和 PP 组取最小值。模型加载会校验 PP 层数，以及注意力 head、KV head、MLP 中间维度和词表大小对 TP 的可整除性。

## 启动显存和 KV 布局

在两张 RTX 4090 上运行 Qwen3-0.6B FP16，分配 32 页、每页 256 token。对照提交为 `8b61eb9`。权重列按去重后的 GPU tensor storage 统计，包括运行时打包的投影。启动峰值为从加载开始至 KV 池创建完成的 PyTorch 峰值 allocated 显存。以下取每个配置占用较高的 rank。

| 拓扑 | 权重 MiB | 启动显存峰值 MiB | 每 rank KV 层 × head | 每页 MiB |
|---|---:|---:|---:|---:|
| 单卡对照 | 1696.88 | 2593.89 | 28 × 8 | 28 |
| TP2 | 1556.88 → 848.50 | 2481.89 → 1306.51 | 28 × 8 → 28 × 4 | 28 → 14 |
| PP2 | 1416.88 → 996.81 | 2313.89 → 1445.82 | 28 × 8 → 14 × 8 | 28 → 14 |

TP2 的首层本地融合 QKV 矩阵由 `4096 × 1024` 缩至 `2048 × 1024`，Gate/Up 由 `6144 × 1024` 缩至 `3072 × 1024`。PP2 保留每层的投影形状，每张卡驻留 14 层。给 rank 1 额外占用 128 MiB 后，TP2 的本地预算为 56、47 页，两个 rank 均分配 47 页。PP2 对应 46、37 页，均分配 37 页。两组均完成生成并回收全部页。

## 生成一致性与吞吐

固定输入，FP16 贪心生成 32 token，关闭 EOS，每组预热 1 次并取 3 次测量的中位数。每行的吞吐单位为生成 token/s，统计一个模型副本的总输出，TP 和 PP 不重复计数。`combined` 同时使用 FlashAttention、融合算子、编译 Prefill、Decode CUDA Graph 和异步 Decode。

| 输入 / 请求数 | 配置 | 单卡 | TP2 | PP2 |
|---|---|---:|---:|---:|
| 128 / 1 | eager | — | 23.03 | 27.68 |
| 128 / 1 | graph | — | 333.99 | 406.60 |
| 128 / 1 | compile-graph | — | 321.02 | 407.77 |
| 128 / 1 | combined | — | 324.37 | 419.77 |
| 512 / 4 | graph | 622.08 | 507.61 | 811.87 |
| 512 / 4 | compile-graph | 575.37 | 480.35 | 812.49 |

同一负载的生成 token 在所有测量轮、rank 和配置中与单卡一致。128 token 的单卡输出沿用同输入的 #34 记录。双卡组合配置在 128/1 每轮累计执行 2 次编译 Prefill、62 次图回放。512/4 每轮累计执行 10 次编译 Prefill、70 次图回放，两种拓扑均未回退到 eager Decode。

四进程 Gloo 使用多 shard 的稠密 Qwen3 小型 checkpoint 验证 TP2×PP2 的本地权重形状、绑定词表、本地 KV 布局、贪心输出、种子采样与 KV 回收。逐 rank 改用不同随机状态时，四个 rank 依然收到一致的采样结果。四卡 NCCL 组合待有四张空闲 GPU 时补测。

## 复现

先令 `MODEL` 指向本地 checkpoint，`CUDA_VISIBLE_DEVICES` 指定两张空闲 GPU。将 `--tensor-parallel-size 2` 换成 `--pipeline-parallel-size 2` 可运行 PP2。调整 `--mode` 和负载可复现上表。

```bash
PYTHONPATH=. python -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmarks/end_to_end/distributed.py --model "$MODEL" \
  --tensor-parallel-size 2 --mode compile-graph --prompt-length 512 \
  --batch-size 4 --output-tokens 32 --warmup 1 --repeats 3 --out /tmp/tp2.json

python -m pytest -q tests/integration/distributed/test_rank_local_qwen.py
MANGO_DISTRIBUTED_GPU_TESTS=1 MANGO_TEST_MODEL="$MODEL" \
  python -m pytest -q tests/integration/test_pipeline_gpu.py
```

逐 rank 布局、自动容量及吞吐原始数据见 [sharding.json](../../../benchmarks/reports/pr-0035/sharding.json)。
