# Online HTTP benchmark

`online.py` measures a running Mango-Infer service over real localhost HTTP. It
supports the native `/generate`, OpenAI-compatible `/v1/chat/completions`, and
`/v1/completions` routes, with complete or streaming responses, bounded
concurrency, controlled request arrival, and optional slow-consumer or early
disconnect behavior.

The client records wall-clock completion latency, first response/token time,
output token count, response bytes, response chunks, errors, and an approximate
TPOT derived from the first generated token and completion. For streaming Chat
requests the harness asks for `stream_options.include_usage=true`, so token
counts come from the terminal usage event. The service-side Prometheus
histograms are the authoritative latency aggregation; client results include
network and JSON/SSE processing overhead.

Run from the repository root against a service already listening on port 8003:

```bash
PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python \
  benchmarks/throughput/online.py \
  --url http://127.0.0.1:8003 \
  --interface native \
  --requests 20 --concurrency 4 --warmup 2 \
  --output-tokens 320 \
  --out benchmarks/reports/pr-0017/native-http.json
```

Compare the OpenAI-compatible routes with the same workload:

```bash
PYTHONPATH=. /home/antl/hyx/env/mangoinfer/bin/python \
  benchmarks/throughput/online.py \
  --url http://127.0.0.1:8003 \
  --interface chat --stream \
  --requests 20 --concurrency 4 --warmup 2 \
  --output-tokens 320 \
  --out benchmarks/reports/pr-0017/chat-stream.json
```

Use `--arrival-interval-ms` to control request arrival, `--prompt-repeats` to
exercise longer inputs, `--slow-consumer-ms` to delay each received stream
chunk, and `--disconnect-after-chunks` to verify cancellation and KV recovery.
A run with `--concurrency 1` is serial; `--concurrency >1` measures shared
scheduler behavior. Warmup samples are excluded from the report.

The report stores raw samples and summary percentiles. `throughput_req_s` and
`throughput_output_tok_s` use the measured batch wall interval, while latency
percentiles use per-request client samples. Do not compare reports made with
different model, flags, prompt, output limit, or warmup settings.
