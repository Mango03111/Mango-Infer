import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

root = Path("/home/antl/hyx/Mango-Infer")
work = Path("/tmp/mango-stage101")
python = "/home/antl/hyx/env/mangoinfer/bin/python"
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(root))
flags = [
    "--model",
    "/home/antl/llm_model/Qwen3-0.6B",
    "--device",
    "cuda:0",
    "--attention",
    "flash",
    "--fast-ops",
    "--cuda-graph",
    "--async-decode",
]
prompt = "请简要解释 KV Cache 的作用。"
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
log = (work / "client-server.log").open("w")
server = subprocess.Popen(
    [python, "-m", "mango.entrypoints.service", *flags, "--port", str(port)],
    cwd=root,
    env=env,
    stdout=log,
    stderr=log,
)
results = {}
try:
    deadline = time.monotonic() + 120
    while True:
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as response:
                if json.load(response)["status"] == "ok":
                    break
        except urllib.error.URLError:
            if server.poll() is not None or time.monotonic() > deadline:
                raise
            time.sleep(0.1)
    req = urllib.request.Request(
        base + "/generate",
        data=json.dumps(
            {"prompt": prompt, "sampling": {"max_new_tokens": 32, "temperature": 0}}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        expected = json.load(response)
    for mode, options in [
        ("text", ["--interval", "4"]),
        ("legacy", ["--legacy"]),
        ("jsonl", ["--jsonl", "--interval", "8"]),
    ]:
        proc = subprocess.run(
            [
                python,
                "examples/serving/stream_client.py",
                "--url",
                base + "/generate",
                "--prompt",
                prompt,
                "--max-new-tokens",
                "32",
                *options,
            ],
            cwd=root,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        (work / ("client-" + mode + ".stdout")).write_text(proc.stdout)
        (work / ("client-" + mode + ".stderr")).write_text(proc.stderr)
        assert proc.returncode == 0, (mode, proc.stderr)
        if mode == "jsonl":
            from mango.entrypoints.streaming import StreamAccumulator

            state = StreamAccumulator()
            events = [json.loads(line) for line in proc.stdout.splitlines()]
            for event in events:
                state.update(event)
            assert state.token_ids == expected["token_ids"] and state.text == expected["text"]
            assert len(events) == 5
        else:
            assert proc.stdout == expected["text"] + "\n", (mode, proc.stdout, expected["text"])
        results["client_" + mode] = True
    for mode in ("text", "jsonl", "legacy-jsonl"):
        proc = subprocess.run(
            [
                python,
                "-m",
                "mango.entrypoints.cli",
                *flags,
                "--prompt",
                prompt,
                "--max-new-tokens",
                "32",
                "--stream",
                "--stream-format",
                mode,
                "--stream-interval",
                "4",
            ],
            cwd=root,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        (work / ("cli-" + mode + ".stdout")).write_text(proc.stdout)
        (work / ("cli-" + mode + ".stderr")).write_text(proc.stderr)
        assert proc.returncode == 0, (mode, proc.stderr)
        if mode == "text":
            assert proc.stdout == expected["text"] + "\n"
        else:
            from mango.entrypoints.streaming import StreamAccumulator

            state = StreamAccumulator()
            events = [json.loads(line) for line in proc.stdout.splitlines()]
            for event in events:
                state.update(event)
            assert state.token_ids == expected["token_ids"] and state.text == expected["text"]
            assert len(events) == 9
        results["cli_" + mode] = True
    results["port"] = port
    results["tokens"] = len(expected["token_ids"])
    results["all_match_full_json"] = True
    (work / "cli-client-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
finally:
    server.terminate()
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    log.close()
