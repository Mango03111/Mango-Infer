"""Benchmark the unified Engine control and execution path."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from mango.engine import Engine, EngineArgs


def token_ids(length: int, vocab_size: int = 32000) -> tuple[int, ...]:
    if length <= 0:
        raise ValueError("prompt length must be positive")
    return tuple((index * 17 + 11) % vocab_size for index in range(length))


def build_args(args: argparse.Namespace, mode: str) -> EngineArgs:
    use_graph = mode in {"graph", "combined"}
    use_compile = mode in {"compile", "combined"}
    return EngineArgs(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.max_batch_size,
        context_length=args.context_length,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        attention_backend="flash" if use_graph or mode == "flash" else "sdpa",
        fast_ops=mode in {"fast", "graph", "combined"},
        cuda_graph=use_graph,
        compile_prefill=use_compile,
        async_decode=mode == "combined",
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
) -> dict[str, Any]:
    ids = token_ids(prompt_length)
    before_metrics = engine.metrics
    start = time.perf_counter()
    request_ids = [
        engine.submit_tokens(ids, max_new_tokens=output_tokens)
        for _ in range(batch_size)
    ]
    engine.run()
    synchronize(engine.args.device)
    elapsed = time.perf_counter() - start
    outputs = [engine.output(request_id) for request_id in request_ids]
    generated = sum(len(output.token_ids) for output in outputs)
    digest = hashlib.sha256(
        b"".join(token.to_bytes(4, "little") for output in outputs for token in output.token_ids)
    ).hexdigest()
    metrics = engine.metrics
    delta = {
        name: metrics.get(name, 0) - before_metrics.get(name, 0)
        for name in ("control_steps", "prefill_tokens", "decode_tokens")
    }
    return {
        "scenario": scenario,
        "prompt_length": prompt_length,
        "batch_size": batch_size,
        "output_tokens": output_tokens,
        "elapsed_s": elapsed,
        "requests": len(outputs),
        "generated_tokens": generated,
        "throughput_tok_s": generated / elapsed if elapsed else 0.0,
        "output_sha256": digest,
        "control_steps": delta["control_steps"],
        "prefill_tokens": delta["prefill_tokens"],
        "decode_tokens": delta["decode_tokens"],
    }


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for mode in args.modes:
        init_start = time.perf_counter()
        engine = Engine.from_pretrained(build_args(args, mode))
        synchronize(args.device)
        init_elapsed = time.perf_counter() - init_start
        try:
            for prompt_length in args.prompt_lengths:
                for batch_size in args.batch_sizes:
                    if batch_size > args.max_batch_size:
                        raise ValueError("batch size cannot exceed max batch size")
                    scenario = "single" if batch_size == 1 else "continuous"
                    for _ in range(args.warmup):
                        run_trial(
                            engine,
                            prompt_length=prompt_length,
                            batch_size=batch_size,
                            output_tokens=args.output_tokens,
                            scenario=scenario,
                        )
                    trials = [
                        run_trial(
                            engine,
                            prompt_length=prompt_length,
                            batch_size=batch_size,
                            output_tokens=args.output_tokens,
                            scenario=scenario,
                        )
                        for _ in range(args.repeats)
                    ]
                    elapsed = [trial["elapsed_s"] for trial in trials]
                    records.append(
                        {
                            "mode": mode,
                            "prompt_length": prompt_length,
                            "batch_size": batch_size,
                            "scenario": scenario,
                            "init_s": init_elapsed,
                            "median_elapsed_s": statistics.median(elapsed),
                            "median_throughput_tok_s": statistics.median(
                                trial["throughput_tok_s"] for trial in trials
                            ),
                            "trials": trials,
                        }
                    )
        finally:
            engine.close()
    return {
        "model": str(Path(args.model).expanduser().resolve()),
        "device": args.device,
        "modes": args.modes,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "records": records,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--out", required=True)
    parser.add_argument("--modes", nargs="+", choices=["eager", "flash", "fast", "graph", "compile", "combined"], default=["eager"])
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=512)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = benchmark(args)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for record in result["records"]:
        print(
            f"{record['mode']} prompt={record['prompt_length']} "
            f"batch={record['batch_size']} "
            f"{record['median_throughput_tok_s']:.2f} tok/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
