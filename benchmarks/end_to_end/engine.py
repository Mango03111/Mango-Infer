"""Benchmark the unified Engine control and execution path."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from mango.engine import Engine, EngineArgs

MODES = {
    "eager": {},
    "flash": {"attention_backend": "flash"},
    "fast": {"attention_backend": "flash", "fast_ops": True},
    "graph": {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
    "compile": {"attention_backend": "flash", "fast_ops": True, "compile_prefill": True},
    "combined": {
        "attention_backend": "flash",
        "fast_ops": True,
        "cuda_graph": True,
        "compile_prefill": True,
        "async_decode": True,
    },
}
COUNTERS = (
    "control_steps", "prefill_tokens", "decode_tokens", "submitted_requests",
    "completed_requests", "failed_requests", "cancelled_requests", "graph_captures",
    "graph_replays", "compiled_prefills", "lookahead_steps",
)


def positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def token_ids(length: int, vocab_size: int = 32000) -> tuple[int, ...]:
    if length <= 0:
        raise ValueError("prompt length must be positive")
    return tuple((index * 17 + 11) % vocab_size for index in range(length))


def build_args(args: argparse.Namespace, mode: str) -> EngineArgs:
    return EngineArgs(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.max_batch_size,
        context_length=args.context_length,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        max_completed_requests=max(128, args.max_batch_size),
        **MODES[mode],
    )


def synchronize(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def run_trial(
    engine: Engine,
    *,
    prompt_length: int,
    batch_size: int,
    output_tokens: int,
    scenario: str,
    arrival_interval_steps: int = 2,
) -> dict[str, Any]:
    if scenario not in {"single", "batch", "staggered"}:
        raise ValueError("scenario must be single, batch or staggered")
    if min(batch_size, output_tokens, arrival_interval_steps) <= 0:
        raise ValueError("batch size, output tokens and arrival interval must be positive")
    ids = token_ids(prompt_length)
    before_metrics = engine.metrics
    request_ids = []
    first_token_at: dict[str, float] = {}
    submitted_at: dict[str, float] = {}
    arrivals = []
    steps = 0
    synchronize(engine.args.device)
    start = time.perf_counter()
    while len(request_ids) < batch_size or engine.core.has_unfinished:
        if len(request_ids) < batch_size and (
            scenario != "staggered" or steps % arrival_interval_steps == 0
        ):
            count = 1 if scenario == "staggered" else batch_size
            for _ in range(count):
                submitted = time.perf_counter()
                request_id = engine.submit_tokens(ids, max_new_tokens=output_tokens)
                submitted_at[request_id] = submitted
                request_ids.append(request_id)
                arrivals.append({"request_id": request_id, "control_step": steps})
        for result in engine.step():
            if result.token_ids:
                first_token_at.setdefault(result.request_id, time.perf_counter())
        steps += 1
    synchronize(engine.args.device)
    elapsed = time.perf_counter() - start
    outputs = [engine.output(request_id) for request_id in request_ids]
    generated = sum(len(output.token_ids) for output in outputs)
    digest = hashlib.sha256(
        b"".join(token.to_bytes(4, "little") for output in outputs for token in output.token_ids)
    ).hexdigest()
    metrics = engine.metrics
    delta = {name: metrics.get(name, 0) - before_metrics.get(name, 0) for name in COUNTERS}
    if delta["completed_requests"] != batch_size or any(
        output.status.value != "finished" for output in outputs
    ):
        raise RuntimeError("benchmark request completion accounting is incorrect")
    ttft = [1000 * (first_token_at[r] - submitted_at[r]) for r in request_ids]
    record = {
        "scenario": scenario,
        "prompt_length": prompt_length,
        "batch_size": batch_size,
        "output_tokens": output_tokens,
        "elapsed_s": elapsed,
        "requests": len(outputs),
        "generated_tokens": generated,
        "throughput_tok_s": generated / elapsed if elapsed else 0.0,
        "output_sha256": digest,
        "ttft_ms": ttft,
        "median_ttft_ms": statistics.median(ttft),
        "arrivals": arrivals,
        **delta,
        "final_gauges": {
            name: metrics[name] for name in (
                "worker_requests", "worker_unfinished", "unfinished_requests",
                "retained_results", "runtime_retained_results", "kv_free_blocks",
                "kv_reserved_blocks",
            )
        },
    }
    for request_id in request_ids:
        engine.release(request_id)
    return record


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    if max(args.batch_sizes) > args.max_batch_size:
        raise ValueError("batch size cannot exceed max batch size")
    if max(args.prompt_lengths) + args.output_tokens > args.context_length:
        raise ValueError("prompt and output exceed context length")
    for mode in args.modes:
        init_start = time.perf_counter()
        engine = Engine.from_pretrained(build_args(args, mode))
        # Fixed-length workloads make throughput comparable across execution modes.
        engine.core.executor.runtime.eos = set()
        synchronize(args.device)
        init_elapsed = time.perf_counter() - init_start
        try:
            for prompt_length in args.prompt_lengths:
                for batch_size in args.batch_sizes:
                    scenarios = ["single"] if batch_size == 1 else args.scenarios
                    for scenario in scenarios:
                        options = {
                            "prompt_length": prompt_length,
                            "batch_size": batch_size,
                            "output_tokens": args.output_tokens,
                            "scenario": scenario,
                            "arrival_interval_steps": args.arrival_interval_steps,
                        }
                        for _ in range(args.warmup):
                            run_trial(engine, **options)
                        trials = [run_trial(engine, **options) for _ in range(args.repeats)]
                        if any(
                            trial["generated_tokens"] != batch_size * args.output_tokens
                            for trial in trials
                        ):
                            raise RuntimeError("benchmark output length changed")
                        records.append({
                            "mode": mode,
                            "prompt_length": prompt_length,
                            "batch_size": batch_size,
                            "scenario": scenario,
                            "init_s": init_elapsed,
                            "median_elapsed_s": statistics.median(t["elapsed_s"] for t in trials),
                            "median_throughput_tok_s": statistics.median(
                                t["throughput_tok_s"] for t in trials
                            ),
                            "trials": trials,
                        })
        finally:
            engine.close()
    source_hash = hashlib.sha256()
    for path in sorted(Path("mango").rglob("*.py")) + [Path(__file__)]:
        source_hash.update(path.name.encode())
        source_hash.update(path.read_bytes())
    return {
        "model": str(Path(args.model).expanduser().resolve()),
        "device": args.device,
        "hardware": torch.cuda.get_device_name(args.device) if "cuda" in args.device else "CPU",
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        )),
        "source_sha256": source_hash.hexdigest(),
        "workload": "synthetic tokens; greedy; EOS disabled; synchronized timing",
        "modes": args.modes,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "config": vars(args),
        "records": records,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--out", required=True)
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=["eager"])
    parser.add_argument("--prompt-lengths", type=positive, nargs="+", default=[128, 512])
    parser.add_argument("--batch-sizes", type=positive, nargs="+", default=[1, 4])
    parser.add_argument("--scenarios", nargs="+", choices=["batch", "staggered"], default=["batch", "staggered"])
    parser.add_argument("--arrival-interval-steps", type=positive, default=2)
    parser.add_argument("--output-tokens", type=positive, default=32)
    parser.add_argument("--warmup", type=nonnegative, default=1)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--max-batch-size", type=positive, default=4)
    parser.add_argument("--context-length", type=positive, default=2048)
    parser.add_argument("--block-size", type=positive, default=256)
    parser.add_argument("--num-blocks", type=positive, default=32)
    parser.add_argument("--token-budget", type=positive, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = benchmark(args)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for record in result["records"]:
        print(
            f"{record['mode']} {record['scenario']} prompt={record['prompt_length']} "
            f"batch={record['batch_size']} "
            f"{record['median_throughput_tok_s']:.2f} tok/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
