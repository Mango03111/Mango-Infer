"""Measure CUDA hybrid checkpoint reuse and priority recovery on a local model."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from benchmarks.end_to_end.execution import MODES, trial
from mango.engine import Engine, EngineArgs

METRICS = (
    "prefix_hit_tokens", "recurrent_cached_snapshots", "recurrent_snapshot_evictions",
    "recurrent_snapshot_slots", "recurrent_snapshot_bytes", "recompute_cache_hit_tokens",
    "preemptions", "recomputed_tokens", "recurrent_free_slots", "kv_free_blocks",
)


def _scenario(engine, length, batch, output):
    before = engine.metrics
    record = trial(engine, length, batch, output, "batch")
    del record["inter_token_ms"]
    after = engine.metrics
    record["cache"] = {name: after.get(name, 0) for name in METRICS}
    record["prefix_hit_tokens"] = after["prefix_hit_tokens"] - before["prefix_hit_tokens"]
    return record


def _preemption(engine, keep_checkpoint):
    runtime = engine.core.executor.runtime
    runtime.clear_prefix_cache()
    prompt = tuple((i * 17 + 11) % 32000 for i in range(1025))
    low = runtime.add_request(prompt, max_new_tokens=32, ignore_eos=True)
    while len(low.generated_ids) < 8:
        runtime.step()
    high = runtime.add_request([5, 9, 33], max_new_tokens=4, priority=1, ignore_eos=True)
    while not high.finished:
        runtime.step()
    if not keep_checkpoint:
        runtime.clear_prefix_cache()
    before = engine.metrics
    start = time.perf_counter()
    while len(low.generated_ids) < 9:
        runtime.step()
    next_token = time.perf_counter()
    runtime.run()
    after = engine.metrics
    assert low.preemptions == 1 and after["recurrent_free_slots"] == 1
    assert low.prefix_hit_tokens == (1024 if keep_checkpoint else 0)
    record = {
        "first_resumed_token_ms": (next_token - start) * 1000,
        "remaining_throughput_tok_s": 24 / (time.perf_counter() - start),
        "prefix_hit_tokens": low.prefix_hit_tokens,
        "recomputed_tokens": after["recomputed_tokens"] - before["recomputed_tokens"],
        "output_ids": low.generated_ids,
    }
    for request in (low, high):
        runtime.forget(request.request_id)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("fast", "graph", "combined-sync"), default="graph")
    parser.add_argument("--prefix-backend", choices=("none", "hash", "radix"), default="radix")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--long", action="store_true", help="also generate 2048 tokens")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    settings = dict(
        model=args.model, device="cuda:0", dtype="bfloat16", max_batch_size=4,
        context_length=8192, num_blocks=64, token_budget=512, prefix_backend=args.prefix_backend,
        **MODES[args.mode],
    )
    records = {
        "model": Path(args.model).name, "hardware": torch.cuda.get_device_name(),
        "torch": torch.__version__, "mode": args.mode, "prefix_backend": args.prefix_backend,
        "repeat": args.repeat, "cases": [],
    }
    engine = Engine.from_pretrained(EngineArgs(**settings))
    try:
        runtime = engine.core.executor.runtime
        runtime.eos.clear()
        cases = [(4097, 1, 32), (1025, 4, 32)]
        if args.long:
            cases.append((4097, 1, 2048))
        for length, batch, output in cases:
            # Warm kernels and graph shapes, but discard cache entries before each cold run.
            _scenario(engine, length, batch, min(output, 32))
            runtime.clear_prefix_cache()
            _scenario(engine, length, batch, min(output, 32))
            cold, warm = [], []
            for _ in range(args.repeat):
                runtime.clear_prefix_cache()
                cold.append(_scenario(engine, length, batch, output))
                warm.append(_scenario(engine, length, batch, output))
                expected = (length - 1) // 256 * 256 * batch if args.prefix_backend != "none" else 0
                assert cold[-1]["prefix_hit_tokens"] == 0
                assert warm[-1]["prefix_hit_tokens"] == expected
            records["cases"].append({
                "prompt": length, "batch": batch, "output": output, "cold": cold, "repeated": warm,
            })
            print(length, batch, output,
                  [round(statistics.median(ms for r in rows for ms in r["ttft_ms"]), 3)
                   for rows in (cold, warm)], flush=True)
    finally:
        engine.close()
    if args.prefix_backend != "none":
        settings.update(max_batch_size=1, num_blocks=12, kv_policy="dynamic")
        engine = Engine.from_pretrained(EngineArgs(**settings))
        try:
            _preemption(engine, True)
            _preemption(engine, False)
            records["preemption"] = {
                label: [_preemption(engine, keep) for _ in range(args.repeat)]
                for label, keep in (("restore", True), ("recompute", False))
            }
        finally:
            engine.close()
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
