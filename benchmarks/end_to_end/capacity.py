"""Compare bounded-KV batching, pressure recovery and priority arrival latency."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from dataclasses import fields
from pathlib import Path

import torch

from mango.control import PriorityPolicy, Scheduler
from mango.engine import Engine, EngineArgs

MODES = {
    "graph": {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
    "combined": {
        "attention_backend": "flash",
        "fast_ops": True,
        "cuda_graph": True,
        "compile_prefill": True,
        "async_decode": True,
    },
}
COUNTERS = (
    "prefill_tokens",
    "decode_tokens",
    "prefix_hit_tokens",
    "saved_prefill_tokens",
    "preemptions",
    "resumed_requests",
    "recomputed_tokens",
    "recompute_cache_hit_tokens",
    "completed_requests",
    "queue_wait_seconds",
    "kv_released_references",
)


def prompt(index=0, length=513):
    stride = 991 if length == 256 else 109
    return [(i * 17 + 11 + index * stride) % 32000 for i in range(length)]


def trial(engine, scenario):
    length = 256 if scenario == "pressure" else 513
    engine.clear_prefix_cache()
    if scenario == "shared":
        seed = engine.submit_tokens(prompt(), max_new_tokens=32)
        engine.wait(seed)
        engine.release(seed)
    torch.cuda.synchronize()
    before = engine.metrics
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids, submitted, first, last, gaps, finished = [], {}, {}, {}, [], {}

    def submit(index, priority=0):
        arrival = time.perf_counter()
        name = engine.submit_tokens(prompt(index, length), max_new_tokens=32, priority=priority)
        ids.append(name)
        submitted[name] = arrival
        return name

    def observe(events):
        for event in events:
            now = time.perf_counter()
            if event.token_ids:
                first.setdefault(event.request_id, now)
                if event.request_id in last:
                    gaps.append(now - last[event.request_id])
                last[event.request_id] = now
            if event.finished:
                finished[event.request_id] = now

    if scenario == "priority":
        submit(1)
        observe(engine.step())
        for index in (2, 3, 4):
            submit(index, priority=10)
    else:
        for index in range(4):
            submit(0 if scenario == "shared" else index)
    steps = 0
    while engine.core.has_unfinished:
        observe(engine.step())
        steps += 1
        if steps > 4096:
            raise RuntimeError("scheduler did not complete bounded benchmark")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    after = engine.metrics
    outputs = [engine.output(name) for name in ids]
    assert all(o.status.value == "finished" and len(o.token_ids) == 32 for o in outputs)
    assert after["kv_reserved_blocks"] == after["worker_requests"] == 0
    assert after["kv_free_blocks"] + after["prefix_evictable_blocks"] == engine.args.num_blocks
    digest = hashlib.sha256(b"".join(t.to_bytes(4, "little") for o in outputs for t in o.token_ids))
    record = {
        "prompt_tokens_per_request": length,
        "elapsed_s": elapsed,
        "throughput_tok_s": sum(len(o.token_ids) for o in outputs) / elapsed,
        "ttft_ms": [(first[n] - submitted[n]) * 1000 for n in ids],
        "latency_ms": [(finished[n] - submitted[n]) * 1000 for n in ids],
        "mean_tpot_ms": statistics.mean(gaps) * 1000 if gaps else 0,
        "priority_ttft_ms": [(first[n] - submitted[n]) * 1000 for n in ids[1:]]
        if scenario == "priority"
        else [],
        "output_sha256": digest.hexdigest(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "counters": {n: after.get(n, 0) - before.get(n, 0) for n in COUNTERS},
        "final_gauges": {
            n: after.get(n, 0)
            for n in (
                "kv_free_blocks",
                "prefix_evictable_blocks",
                "kv_reserved_blocks",
                "worker_requests",
                "unfinished_requests",
                "kv_high_water_blocks",
                "max_active",
            )
        },
    }
    for name in ids:
        engine.release(name)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--policies", nargs="+", choices=["reserved", "dynamic"], default=["reserved", "dynamic"]
    )
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--blocks", nargs="+", type=int, default=[5, 6, 32])
    parser.add_argument(
        "--backends", nargs="+", choices=["none", "hash", "radix"], default=["none", "hash"]
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or min(args.blocks) < 3:
        parser.error("positive repeats, nonnegative warmup and at least 3 KV blocks required")
    supported = {f.name for f in fields(EngineArgs)}
    records = []
    for mode in args.modes:
        for blocks in args.blocks:
            for backend in args.backends:
                for policy in args.policies:
                    if "kv_policy" not in supported and policy != "reserved":
                        raise ValueError("baseline only supports reserved policy")
                    options = {"kv_policy": policy} if "kv_policy" in supported else {}
                    engine = Engine.from_pretrained(
                        EngineArgs(
                            model=args.model,
                            device="cuda:0",
                            max_batch_size=4,
                            token_budget=1024,
                            context_length=2048,
                            num_blocks=blocks,
                            prefix_backend=backend,
                            **MODES[mode],
                            **options,
                        ),
                        scheduler=Scheduler(policy=PriorityPolicy()),
                    )
                    engine.core.executor.runtime.eos = set()
                    try:
                        for scenario in ("shared", "pressure", "priority"):
                            for _ in range(args.warmup):
                                trial(engine, scenario)
                            trials = [trial(engine, scenario) for _ in range(args.repeats)]
                            record = {
                                "mode": mode,
                                "blocks": blocks,
                                "backend": backend,
                                "policy": policy,
                                "scenario": scenario,
                                "trials": trials,
                                "median_throughput_tok_s": statistics.median(
                                    t["throughput_tok_s"] for t in trials
                                ),
                                "median_ttft_ms": statistics.median(
                                    statistics.median(t["ttft_ms"]) for t in trials
                                ),
                            }
                            records.append(record)
                            print(
                                mode,
                                blocks,
                                backend,
                                policy,
                                scenario,
                                round(record["median_throughput_tok_s"], 2),
                                flush=True,
                            )
                    finally:
                        engine.close()
    source = hashlib.sha256()
    for path in sorted(Path("mango").rglob("*.py")):
        source.update(str(path).encode())
        source.update(path.read_bytes())
    result = {
        "model": args.model,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hardware": torch.cuda.get_device_name(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        "source_sha256": source.hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": vars(args),
        "records": records,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
