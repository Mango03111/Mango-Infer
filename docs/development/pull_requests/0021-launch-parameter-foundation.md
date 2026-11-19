# PR #21 · 统一启动参数与兼容别名

阶段 10.5.2，已以单一 commit `c01faff` 合入 `master`，分支 `feature/launch-parameter-foundation`，基线 `22c909d`。[GitHub PR #21](https://github.com/Mango03111/Mango-Infer/pull/21)

此前服务入口通过 TOML 覆盖命令行默认值，离线入口只读 CLI，直接设置环境变量需要配置文件显式引用。现在两种入口共用参数解析，顺序为 CLI → TOML → `MANGO_*` → 代码默认值。每层先将别名映射到统一字段。同层两种拼写的值相同即可同时使用，值不同时会报错。CLI 中重复指定列表项会合成该层的列表，并覆盖低优先级列表。

| CLI 兼容参数 | Mango 参数 | TOML 兼容键 |
|---|---|---|
| `--max-model-len` | `--context-length` | `max_model_len` |
| `--max-num-seqs` | `--max-batch-size` | `max_num_seqs` |
| `--max-num-batched-tokens` | `--token-budget` | `max_num_batched_tokens` |
| `--enable-prefix-caching` | `--prefix-backend hash` | `enable_prefix_caching = true` |
| `--no-enable-prefix-caching` | `--prefix-backend none` | `enable_prefix_caching = false` |

参考本地 vLLM 源码 `92b52792da` 的 `vllm/engine/arg_utils.py` 参数分组与上述命名。Mango 的上下文窗口、批次上限和单步 token 预算沿用自身调度器约束。需要 radix 缓存时使用 `--prefix-backend radix`。TP/PP/DP、KV dtype、量化、工具调用、可选推理解析器、多模态和推测解码等选项会在启动时报告对应能力尚未实现。

`LaunchParser` 用注册的参数定义验证 TOML 与环境变量的类型和枚举。配置文件支持 `${NAME:-fallback}`，经过插值的参数仍标记为来自配置文件。服务启动日志记录规范化配置及来源，并仅记录 API Key 认证是否开启。Worker 在加载模型前校验运行时配置，加载完成后记录解析出的 GPU、dtype、注意力后端和实际 KV 块数。`CUDA_VISIBLE_DEVICES` 由调用方配置，`--device` 使用进程内的逻辑设备号。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" MANGO_DTYPE=bfloat16 mango-serve \
  --model "$MODEL_DIR" --device cuda:0 --port 8003 \
  --max-model-len 1024 --max-num-seqs 1 --max-num-batched-tokens 128 \
  --num-blocks 8 --enable-prefix-caching --log-format json
```

将入口换成 `mango`、去掉服务参数并加入 `--prompt 'KV cache' --max-new-tokens 8 --json` 可验证离线入口。CPU 与 GPU 回归使用 Python 3.12，另通过 `compileall`、变更 Python 文件 Ruff 检查与 `git diff --check`。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python -m pytest -q
CUDA_VISIBLE_DEVICES="$GPU_ID" MANGO_GPU_TESTS=1 MANGO_TEST_MODEL="$MODEL_DIR" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python -m pytest -q
```

GPU 2（RTX 4090）使用 Qwen3-0.6B、BF16、SDPA、batch 1，按基线 → 当前 → 当前 → 基线依次启动服务。每轮先检查 `/health/ready`，预热两次，再串行发送五次请求。`POST /generate` 的 prompt 为 `KV cache stores attention keys and values. Explain its purpose.`，sampling 配置 `max_new_tokens=128`、`temperature=0`、`ignore_eos=true`。基线把示例中的别名换为原生参数。每组记录客户端收到完整 HTTP 响应的延迟，且输出 token ID 的 SHA-256 完全一致。新版还验证了启动日志和离线 JSON 输出。

| 版本 | 稳态样本 | 128 token ÷ 延迟中位数 |
|---|---:|---:|
| 基线原生参数 | 10 | 26.49 tok/s |
| 当前兼容参数 | 10 | 26.95 tok/s |

当前两轮的中位吞吐分别为 26.97 和 26.39 tok/s。样本用于检验启动重构及参数等价性，轮次波动覆盖了基线和当前版本的差值。[原始 HTTP 样本](../../../benchmarks/reports/pr-0021/http-comparison.json)
