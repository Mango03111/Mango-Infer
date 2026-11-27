"""Matched execution benchmark with cold capture costs and per-request timing."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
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
    "flash": {"attention_backend": "flash"},
    "fast": {"attention_backend": "flash", "fast_ops": True},
    "graph": {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
    "compile": {"attention_backend": "flash", "fast_ops": True, "compile_prefill": True},
    "combined-sync": {
        "attention_backend": "flash",
        "fast_ops": True,
        "cuda_graph": True,
        "compile_prefill": True,
    },
    "combined": {
        "attention_backend": "flash",
        "fast_ops": True,
        "cuda_graph": True,
        "compile_prefill": True,
        "async_decode": True,
    },
}
FEATURES = ("gpu_metadata", "fused_norm_rope", "fused_add_norm")
COUNTERS = (
    "prefill_tokens",
    "decode_tokens",
    "completed_requests",
    "graph_captures",
    "graph_replays",
    "graph_eager_fallbacks",
    "lookahead_steps",
    "compiled_prefills",
    "metadata_rebuilds",
    "gpu_metadata_updates",
    "graph_metadata_direct_replays",
)


def source_hash():
    digest = hashlib.sha256()
    for path in sorted(Path("mango").rglob("*.py")):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def trial(engine, prompt_length, batch, output_tokens, scenario, *, include_token_ids=False):
    runtime = engine.core.executor.runtime
    before = engine.metrics
    ids, arrivals, first, last, completed, intervals = [], {}, {}, {}, {}, {}
    prompt = tuple((i * 17 + 11) % 32000 for i in range(prompt_length))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    steps = 0
    while len(ids) < batch or engine.core.has_unfinished:
        if len(ids) < batch and (scenario != "staggered" or steps % 2 == 0):
            for _ in range(1 if scenario == "staggered" else batch):
                now = time.perf_counter()
                rid = engine.submit_tokens(prompt, max_new_tokens=output_tokens)
                arrivals[rid] = now
                ids.append(rid)
        for event in engine.step():
            now = time.perf_counter()
            if event.token_ids:
                first.setdefault(event.request_id, now)
                if event.request_id in last:
                    intervals.setdefault(event.request_id, []).append(now - last[event.request_id])
                last[event.request_id] = now
            if event.finished:
                completed[event.request_id] = now
        steps += 1
        if steps > 4096:
            raise RuntimeError("execution benchmark exceeded bounded step limit")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    metrics = engine.metrics
    outputs = [engine.output(rid) for rid in ids]
    if any(o.status.value != "finished" or len(o.token_ids) != output_tokens for o in outputs):
        raise RuntimeError("unexpected request completion or output length")
    digest = hashlib.sha256()
    for output in outputs:
        for token in output.token_ids:
            digest.update(token.to_bytes(4, "little"))
    record = {
        "elapsed_s": elapsed,
        "generated_tokens": batch * output_tokens,
        "throughput_tok_s": batch * output_tokens / elapsed,
        "ttft_ms": [(first[rid] - arrivals[rid]) * 1000 for rid in ids],
        "latency_ms": [(completed[rid] - arrivals[rid]) * 1000 for rid in ids],
        "tpot_ms": [(last[rid] - first[rid]) * 1000 / (output_tokens - 1) for rid in ids],
        "inter_token_ms": {rid: [value * 1000 for value in intervals.get(rid, [])] for rid in ids},
        "output_sha256": digest.hexdigest(),
        "counters": {key: metrics.get(key, 0) - before.get(key, 0) for key in COUNTERS},
        "gauges": {
            key: metrics[key]
            for key in (
                "worker_requests",
                "unfinished_requests",
                "runtime_retained_results",
                "kv_reserved_blocks",
                "kv_free_blocks",
                "prefix_evictable_blocks",
            )
        },
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "resident_allocated_bytes": torch.cuda.memory_allocated(),
        "retained_results": metrics["retained_results"],
        "graph_batches": sorted(runtime._graphs),
    }
    if include_token_ids:
        record["output_token_ids"] = [list(output.token_ids) for output in outputs]
    for rid in ids:
        engine.release(rid)
    return record


def benchmark(args):
    supported = {field.name for field in fields(EngineArgs)}
    flags = {name: args.variant != "baseline" and args.variant != f"no_{name}" for name in FEATURES}
    if args.variant != "baseline" and not set(FEATURES) <= supported:
        raise ValueError("requested optimized variant on a baseline without feature flags")
    records = []
    for mode in args.modes:
        init = time.perf_counter()
        engine = Engine.from_pretrained(
            EngineArgs(
                model=args.model,
                device="cuda:0",
                max_batch_size=max(args.batch_sizes),
                context_length=args.context_length,
                token_budget=args.token_budget,
                num_blocks=args.num_blocks,
                **MODES[mode],
                **{key: value for key, value in flags.items() if key in supported},
            )
        )
        engine.core.executor.runtime.eos = set()
        runtime = engine.core.executor.runtime
        # The synchronized capture timer is used only on uncaptured shapes.
        captures = []
        original_graph = runtime._decode_graph

        def graph(
            tensors, max_key, runtime=runtime, original_graph=original_graph, captures=captures,
            **kwargs,
        ):
            missing = tensors[0].numel() not in runtime._graphs
            if missing:
                torch.cuda.synchronize()
                capture_start = time.perf_counter()
            result = original_graph(tensors, max_key, **kwargs)
            if missing:
                torch.cuda.synchronize()
                captures.append(
                    {
                        "batch": tensors[0].numel(),
                        "first_decode_graph_ms": (time.perf_counter() - capture_start) * 1000,
                    }
                )
            return result

        runtime._decode_graph = graph
        torch.cuda.synchronize()
        init_seconds = time.perf_counter() - init
        try:
            for length in args.prompt_lengths:
                for batch in args.batch_sizes:
                    for scenario in ["single"] if batch == 1 else args.scenarios:
                        params = (engine, length, batch, args.output_tokens, scenario)
                        capture_begin = len(captures)
                        cold = trial(*params)
                        for _ in range(args.warmup):
                            trial(*params)
                        trials = [trial(*params) for _ in range(args.repeats)]
                        record = {
                            "mode": mode,
                            "prompt_length": length,
                            "batch_size": batch,
                            "scenario": scenario,
                            "init_s": init_seconds,
                            "cold": cold,
                            "captures": captures[capture_begin:],
                            "trials": trials,
                        }
                        for dest, key in (
                            ("throughput_tok_s", "throughput_tok_s"),
                            ("ttft_ms", "ttft_ms"),
                            ("tpot_ms", "tpot_ms"),
                            ("latency_ms", "latency_ms"),
                        ):
                            record[f"median_{dest}"] = statistics.median(
                                statistics.median(t[key]) if isinstance(t[key], list) else t[key]
                                for t in trials
                            )
                        records.append(record)
                        print(
                            mode,
                            length,
                            batch,
                            scenario,
                            round(record["median_throughput_tok_s"], 2),
                            flush=True,
                        )
        finally:
            engine.close()
            del runtime._decode_graph
        del params, engine, runtime, original_graph, graph
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        # Save each completed mode so failed experiments retain diagnosis data.
        result = {
            "config": vars(args),
            "variant_flags": flags,
            "model": args.model,
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("transformers", "flash-attn", "flashinfer-python", "triton")
            },
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "hardware": torch.cuda.get_device_name(),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "working_tree_dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], text=True)
            ),
            "source_sha256": source_hash(),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "records": records,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--variant", choices=["baseline", "all", *[f"no_{n}" for n in FEATURES]], default="all"
    )
    parser.add_argument(
        "--modes", nargs="+", choices=list(MODES), default=["fast", "graph", "combined"]
    )
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument(
        "--scenarios", nargs="+", choices=["batch", "staggered"], default=["batch", "staggered"]
    )
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--token-budget", type=int, default=1024)
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if (
        args.output_tokens < 2
        or args.repeats < 1
        or args.warmup < 0
        or min(args.batch_sizes) < 1
        or min(args.prompt_lengths) < 1
        or args.token_budget < 1
        or max(args.prompt_lengths) + args.output_tokens > args.context_length
        or max(args.batch_sizes) * ((max(args.prompt_lengths) + args.output_tokens + 255) // 256)
        > args.num_blocks
    ):
        parser.error("invalid output/warmup/repeat/context/capacity limits")
    benchmark(args)


if __name__ == "__main__":
    main()
