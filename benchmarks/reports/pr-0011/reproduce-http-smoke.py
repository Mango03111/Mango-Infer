import concurrent.futures
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from benchmarks.end_to_end.execution import source_hash

root = Path("/home/antl/hyx/Mango-Infer")
work = Path("/tmp/mango-stage10")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(root))
command = [
    "/home/antl/hyx/env/mangoinfer/bin/python",
    "-m",
    "mango.entrypoints.service",
    "--model",
    "/home/antl/llm_model/Qwen3-0.6B",
    "--device",
    "cuda:0",
    "--attention",
    "flash",
    "--fast-ops",
    "--cuda-graph",
    "--async-decode",
    "--max-batch-size",
    "4",
    "--host",
    "127.0.0.1",
    "--port",
    str(port),
]
log = (work / "http-server.log").open("w")
proc = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=log)


def get(path):
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return json.load(response)


def post(payload):
    req = urllib.request.Request(
        base + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=120)


try:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            if get("/health")["status"] == "ok":
                break
        except (urllib.error.URLError, TimeoutError):
            if proc.poll() is not None:
                raise RuntimeError("HTTP server exited during startup")
            time.sleep(0.1)
    else:
        raise RuntimeError("HTTP server startup timeout")
    payload = {
        "prompt": "请解释 KV Cache。",
        "sampling": {
            "max_new_tokens": 16,
            "temperature": 0.8,
            "top_k": 20,
            "top_p": 0.9,
            "min_p": 0.05,
            "seed": 17,
            "ignore_eos": True,
        },
    }
    with post(payload) as response:
        offline = json.load(response)
    with post({**payload, "stream": True}) as response:
        chunks = [json.loads(line) for line in response]
    tokens, text = [], ""
    for chunk in chunks:
        tokens[chunk["token_offset"] :] = chunk["token_ids"]
        text = text[: chunk["text_offset"]] + chunk["delta_text"]
    assert tokens == offline["token_ids"] and text == offline["text"]
    assert sum(c["finished"] for c in chunks) == 1
    assert len(tokens) == 16

    def concurrent_one(i):
        with post(
            {
                "prompt": f"请求{i}，解释前缀缓存。",
                "sampling": {"max_new_tokens": 16, "ignore_eos": True},
            }
        ) as response:
            result = json.load(response)
            assert result["finished"] and len(result["token_ids"]) == 16
            return result["request_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        ids = list(executor.map(concurrent_one, range(2)))
    before = get("/metrics")
    with post(
        {
            "prompt": "请详细解释 KV Cache。",
            "stream": True,
            "sampling": {"max_new_tokens": 512, "ignore_eos": True},
        }
    ) as response:
        first = json.loads(response.readline())
        assert not first["finished"]
        # Exit the socket before the output limit is reached.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        metrics = get("/metrics")
        if (
            metrics["unfinished_requests"] == 0
            and metrics["cancelled_requests"] > before["cancelled_requests"]
        ):
            break
        time.sleep(0.02)
    else:
        raise RuntimeError("disconnected HTTP request was not cancelled")
    assert metrics["worker_requests"] == 0 and metrics["kv_reserved_blocks"] == 0
    assert metrics["kv_free_blocks"] == 32
    result = {
        "source_sha256": source_hash(),
        "all_checks_passed": True,
        "transport": "real localhost HTTP/uvicorn",
        "stream_matches_json": True,
        "output_tokens": 16,
        "stream_chunks": len(chunks),
        "terminal_notifications": 1,
        "concurrent_clients": 2,
        "concurrent_request_ids": ids,
        "disconnected_request_id": first["request_id"],
        "cancelled_delta": metrics["cancelled_requests"] - before["cancelled_requests"],
        "final_metrics": metrics,
        "server_command": command,
    }
    (work / "http-smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print("HTTP stream, concurrent clients, disconnect and reclamation passed")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    log.close()
