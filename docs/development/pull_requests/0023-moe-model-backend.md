# 阶段 11 MoE 单卡模型后端

状态：已完成并合入 `master`。PR：[#23](https://github.com/Mango03111/Mango-Infer/pull/23)。合并 commit：`64ed118`。

分支：`feature/moe-model-backend`

目标是把 Qwen3-MoE 的配置识别、专家权重校验、Top-k 路由和本地专家执行接入现有单卡 Paged KV Runtime，同时保留后续 TP/EP 的 dispatch 边界。

## 实现内容

- `mango/models/config.py` 增加 MoE 配置元数据读取。
- `mango/models/weight_loader.py` 使用 safetensors header 检查完整权重名称、层数、专家数和张量形状，不在校验阶段加载权重数据。
- `mango/compute/layers/moe/` 增加 FP32 Router、Top-k、权重归一化、Token dispatch/combine、本地 SwiGLU 专家和专家负载统计。
- `mango/compute/native_model.py` 支持 Qwen3-MoE 的专家层，并复用现有 Paged Attention、KV Cache、Continuous Batching 和 Sampling 流程。
- `mango/compute/runtime.py` 移除 MoE 未实现边界，统一运行时可创建 Qwen3 和 Qwen3-MoE。
- `benchmarks/end_to_end/moe.py` 增加合成 MoE 的吞吐、显存和专家负载记录。

## 完整模型校验

本地 Qwen3-30B-A3B checkpoint 的校验结果：

- 16 个 safetensors 分片。
- 18,867 个张量名称和形状完整匹配。
- 48 层专家均已覆盖。
- 专家张量数量为 `48 × 128 × 3 = 18,432`。
- 模型参数量为 30,532,122,624，权重 dtype 为 BF16。
- CPU 上使用 `ModelRunner.from_pretrained` 成功完成完整权重加载。

权重检查只读取 safetensors header。完整加载由 Transformers 执行，之后由 Mango-Infer Native Runtime 使用同一组参数。

## 正确性验证

执行环境使用 Python 3.12 虚拟环境 `mangoinfer`。

```bash
cd /home/antl/hyx/Mango-Infer
CUDA_VISIBLE_DEVICES=2 /home/antl/hyx/env/mangoinfer/bin/python -m pytest -q
```

结果：`374 passed, 70 skipped`。跳过项是仓库既有的 GPU 资源门控测试。

新增验证包括：

- Router、Top-k 和权重归一化单元测试。
- Dispatch/combine token 顺序恢复测试。
- 本地专家与手工参考实现对照。
- Mango-Infer MoE 层与 Transformers Qwen3-MoE 层数值对照。
- CPU Native Runtime Prefill/Decode 和生成结果对照。
- GPU2 tiny MoE Prefill/Decode 以及 KV 页面释放测试。

完整 Qwen3-30B-A3B 在 CPU 上完成了 3 token Prefill 和 1 token Decode，生成结果正常。CPU BF16 前向与 Transformers 参考 logits 的首选 token 一致，最大绝对误差约 0.594，属于 CPU BF16 算子累积误差。tiny FP32 对照满足 `2e-6` 绝对误差阈值。

## GPU2 合成 benchmark

```bash
CUDA_VISIBLE_DEVICES=2 /home/antl/hyx/env/mangoinfer/bin/python \
  benchmarks/end_to_end/moe.py \
  --device cuda \
  --tokens 32 \
  --hidden-size 128 \
  --intermediate-size 256 \
  --experts 8 \
  --top-k 2 \
  --warmup 2 \
  --repeats 5 \
  --out /tmp/mangoinfer-stage11-moe.json
```

本次结果为约 17,342 tokens/s，峰值显存约 10.2 MB。该数据用于验证 MoE dispatch、专家执行和统计链路，不代表 30B 模型的生产吞吐。

## 当前限制

Qwen3-30B-A3B 的 BF16 权重约 57GB，单张 24GB RTX 4090 无法整体驻留。因此本阶段完成了完整 CPU 加载和 GPU2 tiny MoE 运行验证，未宣称完整 30B 模型在单卡 GPU2 上可运行。完整模型的 GPU 运行需要量化、CPU offload 或后续多卡执行能力。

当前实现使用可读的逐专家 fallback。高性能 fused MoE kernel、TP/EP、量化和专家跨卡通信保留给后续阶段。
