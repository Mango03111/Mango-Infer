"""Measure cold, repeated and forked prefixes through the public Engine API."""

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

from mango.engine import Engine, EngineArgs

MODES = {
    "eager": {},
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
    "completed_requests",
    "prefix_queries",
    "prefix_query_tokens",
    "prefix_hit_tokens",
    "saved_prefill_tokens",
)


def sync():
    torch.cuda.synchronize()


def prompt(length, fork=False, block=256):
    tokens = [(index * 17 + 11) % 32000 for index in range(length)]
    if fork:
        tokens[-block:] = [(token + 107) % 32000 for token in tokens[-block:]]
    return tokens


def drain(engine, tokens, batch, output):
    ids = [engine.submit_tokens(tokens, max_new_tokens=output) for _ in range(batch)]
    engine.run()
    for request_id in ids:
        engine.release(request_id)


def trial(engine, length, batch, output, scenario):
    runtime = engine.core.executor.runtime
    if hasattr(runtime, "clear_prefix_cache"):
        runtime.clear_prefix_cache()
    if scenario != "cold":
        drain(engine, prompt(length), 1, output)
    sync()
    before = engine.metrics
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids = [
        engine.submit_tokens(prompt(length, scenario == "fork"), max_new_tokens=output)
        for _ in range(batch)
    ]
    first = {}
    while engine.core.has_unfinished:
        for result in engine.step():
            if result.token_ids:
                first.setdefault(result.request_id, time.perf_counter())
    sync()
    elapsed = time.perf_counter() - start
    outputs = [engine.output(request_id) for request_id in ids]
    after = engine.metrics
    assert all(o.status.value == "finished" and len(o.token_ids) == output for o in outputs)
    delta = {name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS}
    assert delta["completed_requests"] == batch
    assert delta["prefill_tokens"] + delta["saved_prefill_tokens"] == length * batch
    assert after["kv_reserved_blocks"] == after["worker_requests"] == 0
    digest = hashlib.sha256(b"".join(t.to_bytes(4, "little") for o in outputs for t in o.token_ids))
    record = {
        "elapsed_s": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "throughput_tok_s": batch * output / elapsed,
        "ttft_ms": [1000 * (first[r] - start) for r in ids],
        "output_sha256": digest.hexdigest(),
        **delta,
        "final_gauges": {
            k: after.get(k, 0)
            for k in (
                "kv_free_blocks",
                "kv_reserved_blocks",
                "prefix_cached_blocks",
                "prefix_evictable_blocks",
                "worker_requests",
                "unfinished_requests",
            )
        },
    }
    for r in ids:
        engine.release(r)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["none", "hash", "radix"],
        default=["none", "hash", "radix"],
    )
    parser.add_argument(
        "--modes", nargs="+", choices=list(MODES), default=["eager", "graph", "combined"]
    )
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[512, 1024])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (
        min(args.prompt_lengths + args.batch_sizes + [args.output_tokens, args.repeats]) <= 0
        or args.warmup < 0
        or max(args.batch_sizes) > 4
        or max(args.prompt_lengths) + args.output_tokens > 2048
    ):
        parser.error(
            "positive lengths/repeats, nonnegative warmup, batch <= 4 and context <= 2048 required"
        )
    records = []
    supported = {f.name for f in fields(EngineArgs)}
    for mode in args.modes:
        for backend in args.backends:
            options = {"prefix_backend": backend} if "prefix_backend" in supported else {}
            if not options and backend != "none":
                raise ValueError("baseline supports only none backend")
            engine = Engine.from_pretrained(
                EngineArgs(
                    model=args.model,
                    device="cuda:0",
                    context_length=2048,
                    max_batch_size=4,
                    num_blocks=32,
                    **MODES[mode],
                    **options,
                )
            )
            engine.core.executor.runtime.eos = set()
            try:
                for length in args.prompt_lengths:
                    for batch in args.batch_sizes:
                        for scenario in ("cold", "repeat", "fork"):
                            options = (engine, length, batch, args.output_tokens, scenario)
                            for _ in range(args.warmup):
                                trial(*options)
                            trials = [trial(*options) for _ in range(args.repeats)]
                            record = {
                                "mode": mode,
                                "backend": backend,
                                "prompt_length": length,
                                "batch_size": batch,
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
                                backend,
                                length,
                                batch,
                                scenario,
                                round(record["median_throughput_tok_s"], 2),
                                flush=True,
                            )
            finally:
                engine.close()
    digest = hashlib.sha256()
    for path in sorted(Path("mango").rglob("*.py")):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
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
        "source_sha256": digest.hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": vars(args),
        "records": records,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
