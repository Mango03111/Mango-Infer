"""Minimal serial real-HTTP benchmark; run this identical file against both repos.

The child adds a benchmark-only profiling endpoint, never a production route.
All timed requests use an actual loopback socket and Uvicorn. JSONL frame sizes
are response-body bytes, excluding HTTP headers/chunked transfer framing. The
server times the existing _decode call; no CUDA synchronization is inserted.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROFILE_ROUTE = "/__benchmark_profile"


def source_hash(root):
    digest = hashlib.sha256()
    for path in sorted((root / "mango").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def request(base, path, payload=None):
    req = urllib.request.Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=300)


def get(base, path):
    with request(base, path) as response:
        return json.load(response)


def child(args):
    import torch
    import uvicorn

    from mango.engine import AsyncEngine, Engine, EngineArgs
    from mango.entrypoints.service import GenerationService

    decode = {"decode_calls": 0, "decode_s": 0.0}

    def factory():
        engine = Engine.from_pretrained(EngineArgs(
            model=args.model, device="cuda:0", max_batch_size=4,
            context_length=2048, block_size=256, num_blocks=32, token_budget=512,
            attention_backend="flash", fast_ops=True, cuda_graph=True, async_decode=True,
            prefix_backend="none",
        ))
        original = engine._decode

        def profiled(tokens):
            start = time.perf_counter()
            try:
                return original(tokens)
            finally:
                decode["decode_calls"] += 1
                decode["decode_s"] += time.perf_counter() - start

        engine._decode = profiled
        return engine

    engine = AsyncEngine(factory)
    app = GenerationService(engine)
    metadata = {
        "source_sha256": source_hash(Path.cwd()),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True)),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "hardware": torch.cuda.get_device_name(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "packages": {name: importlib.metadata.version(name) for name in (
            "transformers", "uvicorn", "flash-attn", "flashinfer-python", "triton",
        )},
    }

    async def profiled_app(scope, receive, send):
        if scope["type"] == "http" and scope["path"] == PROFILE_ROUTE:
            async with engine._lock:
                values = await engine._call(lambda: dict(decode))
            usage = resource.getrusage(resource.RUSAGE_SELF)
            await app._json(send, 200, {
                **values, "server_cpu_s": usage.ru_utime + usage.ru_stime,
                "metadata": metadata,
            })
        else:
            await app(scope, receive, send)

    uvicorn.run(profiled_app, host="127.0.0.1", port=args.port, log_level="warning")


def trial(base, prompt, output_tokens, case):
    before = get(base, PROFILE_ROUTE)
    payload = {
        "prompt": prompt, "stream": True,
        "sampling": {"max_new_tokens": output_tokens, "temperature": 0, "ignore_eos": True},
    }
    if case != "baseline":
        format, interval = case.split(":")
        payload["stream_options"] = {"format": format, "interval": int(interval)}
    tokens, text, sizes, terminals, first, visible = [], "", [], 0, None, None
    cpu_start, start = time.process_time(), time.perf_counter()
    with request(base, "/generate", payload) as response:
        version = response.headers.get("x-mango-stream-version", "1")
        for line in response:
            now = time.perf_counter()
            event = json.loads(line)
            if not (0 <= event["token_offset"] <= len(tokens)):
                raise RuntimeError("non-contiguous token output")
            if not (0 <= event["text_offset"] <= len(text)):
                raise RuntimeError("non-contiguous text output")
            tokens[event["token_offset"]:] = event["token_ids"]
            text = text[:event["text_offset"]] + event["delta_text"]
            if event.get("version", 1) == 1 and event["text"] != text:
                raise RuntimeError("legacy snapshot mismatch")
            if first is None and event["token_ids"]:
                first = now - start
            if visible is None and text:
                visible = now - start
            sizes.append(len(line))
            terminals += event["finished"]
            if terminals > 1:
                raise RuntimeError("event after terminal")
    elapsed, client_cpu = time.perf_counter() - start, time.process_time() - cpu_start
    after = get(base, PROFILE_ROUTE)
    metrics = get(base, "/metrics")
    if not (terminals == 1 and event["status"] == "finished" and len(tokens) == output_tokens):
        raise RuntimeError("incomplete generation")
    if any(metrics[k] for k in ("unfinished_requests", "worker_requests", "kv_reserved_blocks")):
        raise RuntimeError("live request after completion")
    if metrics["kv_free_blocks"] != 32:
        raise RuntimeError("KV leak")
    return {
        "case": case, "output_tokens": output_tokens, "prompt_tokens": event["prompt_token_count"],
        "elapsed_s": elapsed, "throughput_tok_s": len(tokens) / elapsed,
        "ttft_ms": first * 1000, "first_text_ms": None if visible is None else visible * 1000,
        "body_bytes": sum(sizes), "frames": len(sizes), "version": version,
        "client_cpu_ms": client_cpu * 1000,
        "server_cpu_ms": (after["server_cpu_s"] - before["server_cpu_s"]) * 1000,
        "decode_ms": (after["decode_s"] - before["decode_s"]) * 1000,
        "decode_calls": after["decode_calls"] - before["decode_calls"],
        "token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "terminal_events": terminals, "kv_free_blocks": metrics["kv_free_blocks"],
    }


def correctness_checks(base, cases):
    payload = {
        "prompt": "请解释中文中的 KV Cache。",
        "sampling": {"max_new_tokens": 16, "temperature": 0.8, "top_k": 20,
                     "top_p": 0.9, "min_p": 0.05, "seed": 17, "ignore_eos": True},
    }
    with request(base, "/generate", payload) as response:
        expected = json.load(response)
    checked = []
    for case in cases:
        body = {**payload, "stream": True}
        if case != "baseline":
            format, interval = case.split(":")
            body["stream_options"] = {"format": format, "interval": int(interval)}
        tokens, text, terminal = [], "", 0
        with request(base, "/generate", body) as response:
            for line in response:
                event = json.loads(line)
                tokens[event["token_offset"]:] = event["token_ids"]
                text = text[:event["text_offset"]] + event["delta_text"]
                terminal += event["finished"]
        assert terminal == 1 and event["status"] == "finished"
        assert tokens == expected["token_ids"] and text == expected["text"]
        checked.append(case)

    def one(i):
        with request(base, "/generate", {**payload, "prompt": f"请求{i}解释 KV Cache。"}) as r:
            result = json.load(r)
            assert result["status"] == "finished" and len(result["token_ids"]) == 16
            return result["request_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        ids = list(executor.map(one, range(2)))
    assert len(set(ids)) == 2
    before = get(base, "/metrics")
    with request(base, "/generate", {
        "prompt": "请解释 KV Cache。", "stream": True,
        "sampling": {"max_new_tokens": 512, "ignore_eos": True},
    }) as response:
        assert not json.loads(response.readline())["finished"]
    deadline = time.monotonic() + 30
    while True:
        metrics = get(base, "/metrics")
        if (metrics["unfinished_requests"] == 0
                and metrics["cancelled_requests"] > before["cancelled_requests"]):
            break
        if time.monotonic() > deadline:
            raise RuntimeError("HTTP disconnect did not reclaim request")
        time.sleep(0.01)
    assert metrics["kv_free_blocks"] == 32 and metrics["worker_requests"] == 0
    return {"full_vs_seeded_stream": checked, "concurrent_clients": 2,
            "disconnect_cancelled": True, "kv_free_blocks": 32}


def external_requests():
    try:
        return get("http://127.0.0.1:8003", "/metrics")["submitted_requests"]
    except (urllib.error.URLError, KeyError):
        return None


def parent(args):
    root = Path(args.repo).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(PYTHONPATH=str(root), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, str(Path(__file__).resolve()), "--child", "--port", str(port),
               "--model", args.model]
    started = time.perf_counter()
    external_before = external_requests()
    log = out.with_suffix(".server.log").open("w")
    proc = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=log)
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                if get(base, "/health")["status"] == "ok":
                    break
            except (urllib.error.URLError, TimeoutError):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"benchmark server failed; see {log.name}") from None
                time.sleep(0.1)
        startup = time.perf_counter() - started
        metadata = get(base, PROFILE_ROUTE)["metadata"]
        checks = correctness_checks(base, args.cases)
        records, warmup_records = [], []
        reference = {}
        for prompt_repeat in args.prompt_repeats:
            prompt = "请简要解释 KV Cache 的作用。" * prompt_repeat
            for output_tokens in args.output_tokens:
                for case in args.cases:
                    for repeat in range(args.warmup + args.repeats):
                        row = trial(base, prompt, output_tokens, case)
                        row.update(prompt_repeat=prompt_repeat, trial=repeat - args.warmup)
                        key = (prompt_repeat, output_tokens)
                        hashes = (row["token_sha256"], row["text_sha256"])
                        if reference.setdefault(key, hashes) != hashes:
                            raise RuntimeError("output differs across repeated cases")
                        (warmup_records if repeat < args.warmup else records).append(row)
                    print(f"done prompt={prompt_repeat} tokens={output_tokens} case={case}", flush=True)
        external_after = external_requests()
        result = {
            **metadata, "model": args.model, "correctness_checks": checks,
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "runtime": "flash+fast_ops+cuda_graph+async_decode; prefix=none; batch=4; blocks=32",
            "transport": "real localhost HTTP/uvicorn, serial clients",
            "repeats": args.repeats, "warmup": args.warmup, "startup_s": startup,
            "external_8003_submitted_before": external_before,
            "external_8003_submitted_after": external_after,
            "external_traffic_detected": external_before != external_after,
            "records": records, "warmup_records": warmup_records,
        }
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        if result["external_traffic_detected"]:
            raise RuntimeError("external requests overlapped; do not use these timing results")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out")
    parser.add_argument("--cases", nargs="+", default=["delta:1", "delta:4", "delta:8", "legacy:1"])
    parser.add_argument("--prompt-repeats", nargs="+", type=int, default=[1, 32])
    parser.add_argument("--output-tokens", nargs="+", type=int, default=[32, 256, 512])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.child:
        child(args)
    else:
        if not args.out or args.repeats < 1 or args.warmup < 1:
            parser.error("--out and positive warmup/repeats are required")
        if any(n < 1 for n in [*args.prompt_repeats, *args.output_tokens]):
            parser.error("prompt repeats and output tokens must be positive")
        for case in args.cases:
            if case != "baseline":
                try:
                    format, interval = case.split(":")
                    valid = format in ("delta", "legacy") and int(interval) > 0
                except ValueError:
                    valid = False
                if not valid:
                    parser.error("cases must be baseline, delta:N or legacy:N with N>0")
        parent(args)


if __name__ == "__main__":
    main()
