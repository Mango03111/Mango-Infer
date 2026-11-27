# PR #37 模型列表响应换行

Issue [#14](https://github.com/Mango03111/Mango-Infer/issues/14) 报告 `curl` 请求 `GET /v1/models` 后，终端提示符与 JSON 出现在同一行。该接口现在在序列化后的 JSON 文档末尾追加一个 LF。HTTP 状态为 `200`，内容类型为 `application/json; charset=utf-8`。

## 真实服务验证

在单张 RTX 4090 上使用 Qwen3-0.6B BF16 和 SDPA 启动服务。复现时将 `GPU_ID` 和 `MODEL_DIR` 替换为可用设备和本地模型路径。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" mango-serve \
  --model "$MODEL_DIR" --host 127.0.0.1 --port 8003 \
  --device cuda:0 --dtype bfloat16 --attention sdpa \
  --max-model-len 2048 --num-blocks 32
```

```bash
curl -fsS http://127.0.0.1:8003/v1/models
curl -fsS http://127.0.0.1:8003/v1/models | tail -c 2 | od -An -tx1
```

修复前响应体以 `}` 结尾，普通 `curl` 输出和下一个提示符连在一起。修复后响应体的最后两个字节为 `7d 0a`，提示符落到下一行，JSON 仍可正常解析并返回模型 ID `Qwen3-0.6B`。

同时检查了 `/health/ready`、`/version`、`/server_info`、`/metrics` 和 `/metrics/prometheus`。前四个 JSON 诊断接口可解析，末尾没有 LF。Prometheus 文本响应以 LF 结尾。本阶段验收范围为模型列表。

## 回归检查

新增断言在修复前因缺少 `}\n` 失败，修复后通过。测试同时检查状态码、内容类型和模型 ID。`CUDA_VISIBLE_DEVICES="$GPU_ID" make check PYTHON=python` 在空闲设备上通过，结果为 400 passed、80 skipped，Python 编译检查通过。首次运行使用了被占用的默认设备，四个 CUDA 相关测试因显存不足失败，切换到空闲设备后全部通过。
