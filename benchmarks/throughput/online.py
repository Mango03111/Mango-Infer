"""Measure a running Mango-Infer HTTP service with bounded client samples.

The harness intentionally talks to an existing service. It records client wall
latency, first response/token time, response bytes/chunks and output tokens, so
streaming and non-streaming runs share the same measurement boundary.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(slots=True)
class Sample:
    ok: bool
    status_code: int
    latency_s: float
    ttft_s: float | None
    tpot_s: float | None
    output_tokens: int | None
    response_bytes: int
    response_chunks: int
    error: str | None = None


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * quantile) - 1))
    return ordered[index]


def _payload(args: argparse.Namespace) -> dict:
    prompt = args.prompt * args.prompt_repeats
    if args.interface == "native":
        payload = {
            "prompt": prompt,
            "stream": args.stream,
            "sampling": {"max_new_tokens": args.output_tokens, "temperature": 0},
        }
        if args.stream:
            payload["stream_options"] = {"format": "delta", "interval": args.stream_interval}
        return payload
    if args.interface == "chat":
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": args.stream,
            "max_tokens": args.output_tokens,
            "temperature": 0,
            "thinking": False,
        }
    else:
        payload = {
            "model": args.model,
            "prompt": prompt,
            "stream": args.stream,
            "max_tokens": args.output_tokens,
            "temperature": 0,
        }
    if args.stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


def _event_from_line(line: bytes, interface: str) -> dict | None:
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    if interface == "native":
        return json.loads(text)
    if not text.startswith("data:"):
        return None
    data = text[5:].strip()
    if data == "[DONE]":
        return {"done": True}
    return json.loads(data)


def _stream_sample(response, args: argparse.Namespace, started: float, status_code: int) -> Sample:
    first = None
    chunks = 0
    output_tokens = None
    response_bytes = 0
    done = False
    try:
        while True:
            line = response.readline()
            if not line:
                break
            response_bytes += len(line)
            event = _event_from_line(line, args.interface)
            if event is None:
                continue
            chunks += 1
            if args.interface == "native":
                token_ids = event.get("token_ids", [])
                if token_ids:
                    output_tokens = max(output_tokens or 0,
                                        int(event.get("token_offset", 0)) + len(token_ids))
                    first = first or time.perf_counter()
                done = bool(event.get("finished"))
            else:
                usage = event.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    output_tokens = int(usage["completion_tokens"])
                choices = event.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                if delta.get("content"):
                    first = first or time.perf_counter()
                done = event.get("done", False) or bool(
                    choices and choices[0].get("finish_reason") is not None
                )
            if args.slow_consumer_ms:
                time.sleep(args.slow_consumer_ms / 1000)
            if args.disconnect_after_chunks and chunks >= args.disconnect_after_chunks:
                break
            if done and args.interface == "native":
                break
    finally:
        response.close()
    elapsed = time.perf_counter() - started
    ttft = None if first is None else first - started
    tpot = None
    if ttft is not None and output_tokens and output_tokens > 1:
        tpot = max(0.0, elapsed - ttft) / (output_tokens - 1)
    return Sample(True, status_code, elapsed, ttft, tpot, output_tokens,
                  response_bytes, chunks)


def one_request(args: argparse.Namespace) -> Sample:
    payload = json.dumps(_payload(args), ensure_ascii=False).encode()
    path = {"native": "/generate", "chat": "/v1/chat/completions",
            "completion": "/v1/completions"}[args.interface]
    request = Request(args.url.rstrip("/") + path, data=payload,
                      headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        response = urlopen(request, timeout=args.timeout)
        if args.stream:
            return _stream_sample(response, args, started, response.status)
        body = response.read()
        response.close()
        elapsed = time.perf_counter() - started
        parsed = json.loads(body)
        if args.interface == "native":
            output_tokens = len(parsed.get("token_ids", []))
        else:
            output_tokens = (parsed.get("usage") or {}).get("completion_tokens")
        return Sample(True, response.status, elapsed, None, None, output_tokens,
                      len(body), 1)
    except HTTPError as exc:
        body = exc.read(512).decode("utf-8", errors="replace")
        return Sample(False, exc.code, time.perf_counter() - started, None, None,
                      None, len(body.encode()), 0, body)
    except (URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        return Sample(False, 0, time.perf_counter() - started, None, None, None, 0, 0, str(exc))


def summarize(samples: list[Sample], wall_seconds: float) -> dict[str, object]:
    successful = [sample for sample in samples if sample.ok]
    latencies = [sample.latency_s for sample in successful]
    ttfts = [sample.ttft_s for sample in successful if sample.ttft_s is not None]
    tpots = [sample.tpot_s for sample in successful if sample.tpot_s is not None]
    token_samples = [sample for sample in successful if sample.output_tokens is not None]
    total_tokens = sum(sample.output_tokens or 0 for sample in token_samples)
    wall = max(float(wall_seconds), 1e-9)
    return {
        "requests": len(samples), "successful": len(successful),
        "failed": len(samples) - len(successful),
        "sample_count_with_tokens": len(token_samples),
        "throughput_req_s": len(successful) / wall if successful else 0.0,
        "throughput_output_tok_s": total_tokens / wall if successful else 0.0,
        "mean_output_tokens": statistics.mean([s.output_tokens for s in token_samples])
        if token_samples else None,
        "latency_s": {name: percentile(latencies, q) for name, q in
                       (("p50", .50), ("p90", .90), ("p99", .99))},
        "ttft_s": {name: percentile(ttfts, q) for name, q in
                    (("p50", .50), ("p90", .90), ("p99", .99))},
        "tpot_s": {name: percentile(tpots, q) for name, q in
                    (("p50", .50), ("p90", .90), ("p99", .99))},
        "response_bytes": sum(sample.response_bytes for sample in samples),
        "response_chunks": sum(sample.response_chunks for sample in samples),
    }


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003")
    parser.add_argument("--model", default="Qwen3-0.6B")
    parser.add_argument("--interface", choices=("native", "chat", "completion"), default="native")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--requests", type=positive, default=8)
    parser.add_argument("--concurrency", type=positive, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--arrival-interval-ms", type=float, default=0.0)
    parser.add_argument("--prompt", default="请解释 KV Cache。")
    parser.add_argument("--prompt-repeats", type=positive, default=1)
    parser.add_argument("--output-tokens", type=positive, default=32)
    parser.add_argument("--stream-interval", type=positive, default=1)
    parser.add_argument("--slow-consumer-ms", type=float, default=0.0)
    parser.add_argument("--disconnect-after-chunks", type=positive)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.arrival_interval_ms < 0 or args.slow_consumer_ms < 0:
        parser.error("warmup and timing options must be non-negative")
    for _ in range(args.warmup):
        sample = one_request(args)
        if not sample.ok:
            raise RuntimeError(f"warmup failed: {sample.error}")
    started = time.perf_counter()
    samples: list[Sample] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = []
        for _ in range(args.requests):
            futures.append(pool.submit(one_request, args))
            if args.arrival_interval_ms:
                time.sleep(args.arrival_interval_ms / 1000)
        for future in futures:
            samples.append(future.result())
    result = {
        "url": args.url, "interface": args.interface, "stream": args.stream,
        "workload": {"requests": args.requests, "concurrency": args.concurrency,
                      "warmup": args.warmup, "arrival_interval_ms": args.arrival_interval_ms,
                      "prompt_repeats": args.prompt_repeats, "output_tokens": args.output_tokens,
                      "slow_consumer_ms": args.slow_consumer_ms,
                      "disconnect_after_chunks": args.disconnect_after_chunks},
        "wall_seconds": time.perf_counter() - started,
        "summary": summarize(samples, time.perf_counter() - started),
        "samples": [asdict(sample) for sample in samples],
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
