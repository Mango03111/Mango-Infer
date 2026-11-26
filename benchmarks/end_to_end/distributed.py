"""Benchmark distributed TP, PP and DP execution on a single workload."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from mango.engine import Engine, EngineArgs

MODES = {
    "eager": {},
    "flash": {"attention_backend": "flash"},
    "fast": {"attention_backend": "flash", "fast_ops": True},
    "graph": {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
    "compile": {"attention_backend": "flash", "fast_ops": True, "compile_prefill": True},
    "compile-graph": {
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


def positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def prompt_tokens(length: int, *, rank_id: int = 0) -> tuple[int, ...]:
    return tuple((index * 17 + 11 + rank_id) % 32000 for index in range(length))


def build_args(args: argparse.Namespace) -> EngineArgs:
    topology = {
        "tensor": args.tensor_parallel_size,
        "pipeline": args.pipeline_parallel_size,
        "data": args.data_parallel_size,
    }
    return EngineArgs(
        model=args.model,
        device="cuda",
        dtype=args.dtype,
        max_batch_size=args.batch_size,
        context_length=args.context_length,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        max_completed_requests=max(128, args.batch_size),
        tensor_parallel_size=topology["tensor"],
        pipeline_parallel_size=topology["pipeline"],
        data_parallel_size=topology["data"],
        distributed_backend="nccl",
        **MODES[args.mode],
    )


def run_trial(
    engine: Engine,
    *,
    args: argparse.Namespace,
    trial: int,
) -> dict[str, Any]:
    rank_id = rank()
    local_tokens = prompt_tokens(args.prompt_length)
    before = engine.metrics
    request_ids: list[str] = []
    barrier()
    synchronize(torch.device("cuda", torch.cuda.current_device()))
    start = time.perf_counter()
    for _ in range(args.batch_size):
        request_ids.append(engine.submit_tokens(local_tokens, max_new_tokens=args.output_tokens))
    while engine.core.has_unfinished:
        engine.step()
    synchronize(torch.device("cuda", torch.cuda.current_device()))
    elapsed = time.perf_counter() - start
    outputs = [engine.output(request_id) for request_id in request_ids]
    generated = sum(len(output.token_ids) for output in outputs)
    digest = hashlib.sha256(
        b"".join(token.to_bytes(4, "little") for output in outputs for token in output.token_ids)
    ).hexdigest()
    after = engine.metrics
    for request_id in request_ids:
        engine.release(request_id)
    result = {
        "rank": rank_id,
        "elapsed_s": elapsed,
        "generated_tokens": generated,
        "throughput_tok_s": generated / elapsed if elapsed else 0.0,
        "output_sha256": digest,
        "completed_requests": after["completed_requests"] - before["completed_requests"],
        "failed_requests": after["failed_requests"] - before["failed_requests"],
        "graph_captures": after.get("graph_captures", 0) - before.get("graph_captures", 0),
        "graph_replays": after.get("graph_replays", 0) - before.get("graph_replays", 0),
        "graph_eager_fallbacks": (
            after.get("graph_eager_fallbacks", 0) - before.get("graph_eager_fallbacks", 0)
        ),
        "compiled_prefills": after.get("compiled_prefills", 0) - before.get("compiled_prefills", 0),
        "trial": trial,
    }
    barrier()
    return result


def collect_trial(local: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    gathered: list[dict[str, Any] | None] = [None] * world_size()
    if dist.is_initialized():
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]
    rows = [row for row in gathered if row is not None]
    distributed_dp = len(rows) > 1 and args.data_parallel_size > 1
    elapsed = max(row["elapsed_s"] for row in rows)
    generated = sum(row["generated_tokens"] for row in rows) if distributed_dp else rows[0]["generated_tokens"]
    return {
        "elapsed_s": elapsed,
        "generated_tokens": generated,
        "throughput_tok_s": generated / elapsed if elapsed else 0.0,
        "rank_results": rows,
        "output_sha256": [row["output_sha256"] for row in rows],
        "completed_requests": sum(row["completed_requests"] for row in rows),
        "failed_requests": sum(row["failed_requests"] for row in rows),
        "graph_captures": sum(row["graph_captures"] for row in rows),
        "graph_replays": sum(row["graph_replays"] for row in rows),
        "graph_eager_fallbacks": sum(row["graph_eager_fallbacks"] for row in rows),
        "compiled_prefills": sum(row["compiled_prefills"] for row in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=tuple(MODES), required=True)
    parser.add_argument("--prompt-length", type=positive, default=128)
    parser.add_argument("--output-tokens", type=positive, default=32)
    parser.add_argument("--batch-size", type=positive, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="float16")
    parser.add_argument("--context-length", type=positive, default=2048)
    parser.add_argument("--block-size", type=positive, default=256)
    parser.add_argument("--num-blocks", type=positive, default=32)
    parser.add_argument("--token-budget", type=positive, default=512)
    parser.add_argument("--tensor-parallel-size", type=positive, default=1)
    parser.add_argument("--pipeline-parallel-size", type=positive, default=1)
    parser.add_argument("--data-parallel-size", type=positive, default=1)
    args = parser.parse_args(argv)
    expected_world = args.tensor_parallel_size * args.pipeline_parallel_size * args.data_parallel_size
    if world_size() != expected_world:
        raise ValueError(f"WORLD_SIZE={world_size()} does not match TP*PP*DP={expected_world}")
    if args.batch_size > 4:
        raise ValueError("this benchmark keeps batch size at most 4")

    engine = Engine.from_pretrained(build_args(args))
    engine.core.executor.runtime.eos = set()
    warmups = []
    records = []
    try:
        for trial in range(args.warmup):
            local = run_trial(engine, args=args, trial=trial)
            warmups.append(collect_trial(local, args))
        for trial in range(args.repeats):
            local = run_trial(engine, args=args, trial=trial)
            records.append(collect_trial(local, args))
    finally:
        engine.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if rank() == 0:
        throughput = [record["throughput_tok_s"] for record in records]
        result = {
            "model": str(Path(args.model).expanduser().resolve()),
            "mode": args.mode,
            "topology": {
                "tensor_parallel_size": args.tensor_parallel_size,
                "pipeline_parallel_size": args.pipeline_parallel_size,
                "data_parallel_size": args.data_parallel_size,
                "world_size": world_size(),
            },
            "workload": {
                "prompt_length": args.prompt_length,
                "output_tokens": args.output_tokens,
                "batch_size": args.batch_size,
                "dtype": args.dtype,
                "warmup": args.warmup,
                "repeats": args.repeats,
            },
            "warmup": warmups,
            "records": records,
            "median_throughput_tok_s": statistics.median(throughput),
            "min_throughput_tok_s": min(throughput),
            "max_throughput_tok_s": max(throughput),
        }
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({
            "mode": args.mode,
            "topology": result["topology"],
            "batch_size": args.batch_size,
            "median_throughput_tok_s": result["median_throughput_tok_s"],
        }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
