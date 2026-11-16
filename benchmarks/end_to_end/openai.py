"""Measure native versus standard text API adaptation over real localhost HTTP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def post(base, path, payload):
    request = urllib.request.Request(
        base + path, data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=300)


def native_trial(base, prompt, tokens):
    payload = {"prompt": prompt, "stream": False,
               "sampling": {"max_new_tokens": tokens, "temperature": 0}}
    start = time.perf_counter()
    with post(base, "/generate", payload) as response:
        body = response.read()
    elapsed = time.perf_counter() - start
    result = json.loads(body)
    return {"interface": "native", "mode": "full", "elapsed_ms": elapsed * 1000,
            "body_bytes": len(body), "chunks": 1, "text": result["text"],
            "token_ids": result["token_ids"]}


def standard_trial(base, prompt, tokens, stream):
    payload = {"model": "Qwen3-0.6B", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": tokens, "temperature": 0, "thinking": False, "stream": stream}
    start = time.perf_counter()
    first = None
    body_bytes = 0
    text = ""
    chunks = 0
    with post(base, "/v1/chat/completions", payload) as response:
        if not stream:
            body = response.read()
            body_bytes = len(body)
            result = json.loads(body)
            text = result["choices"][0]["message"]["content"]
            chunks = 1
            token_ids = []
        else:
            for line in response:
                body_bytes += len(line)
                if first is None:
                    first = time.perf_counter()
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                chunks += 1
                choice = event["choices"][0]
                text += choice["delta"].get("content", "")
            token_ids = []
    elapsed = time.perf_counter() - start
    return {"interface": "standard", "mode": "stream" if stream else "full",
            "elapsed_ms": elapsed * 1000, "ttft_ms": None if first is None else (first - start) * 1000,
            "body_bytes": body_bytes, "chunks": chunks, "text": text, "token_ids": token_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/antl/llm_model/Qwen3-0.6B")
    parser.add_argument("--prompt", default="请简要解释 KV Cache 的作用。")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = Path.cwd()
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(root))
    command = [sys.executable, "-m", "mango.entrypoints.service", "--model", args.model,
               "--device", "cuda:0", "--attention", "flash", "--fast-ops", "--cuda-graph",
               "--async-decode", "--max-batch-size", "4", "--host", "127.0.0.1",
               "--port", str(port)]
    log = Path(args.out).with_suffix(".server.log").open("w")
    process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=log)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(base + "/health", timeout=3) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except (urllib.error.URLError, TimeoutError):
                if process.poll() is not None:
                    raise RuntimeError(f"server exited; inspect {log}") from None
                time.sleep(0.1)
        else:
            raise RuntimeError(f"server startup timeout; inspect {log}")
        records = []
        for _ in range(args.repeats):
            native = native_trial(base, args.prompt, args.tokens)
            full = standard_trial(base, args.prompt, args.tokens, False)
            streamed = standard_trial(base, args.prompt, args.tokens, True)
            if full["text"] != streamed["text"] or not streamed["text"]:
                raise RuntimeError("standard full and SSE output differ")
            native_hash = hashlib.sha256(native["text"].encode()).hexdigest()
            standard_hash = hashlib.sha256(full["text"].encode()).hexdigest()
            for row in (native, full, streamed):
                row.pop("text", None)
                row["text_sha256"] = native_hash if row is native else standard_hash
                row["tokens"] = args.tokens
                records.append(row)
        Path(args.out).write_text(json.dumps({"model": args.model, "port": port,
            "repeats": args.repeats, "records": records}, indent=2) + "\n")
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        log.close()


if __name__ == "__main__":
    main()
