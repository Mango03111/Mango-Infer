"""Measure sampling and public stream/service overhead against offline generation."""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from benchmarks.end_to_end.execution import MODES, source_hash
from mango.engine import AsyncEngine, Engine, EngineArgs, SamplingParams
from mango.entrypoints.service import GenerationService

PROMPT = "请简要解释 KV Cache 的作用。"


def digest(tokens):
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()


def sync_trial(engine, interface, params):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    first = None
    if interface == "offline":
        output = engine.generate(PROMPT, sampling_params=params)
        tokens, text, rid = output.token_ids, output.text, output.request_id
    else:
        tokens, text = [], ""
        for chunk in engine.generate_stream(PROMPT, sampling_params=params):
            if first is None and chunk.token_ids:
                first = time.perf_counter()
            tokens[chunk.token_offset :] = chunk.token_ids
            text = text[: chunk.text_offset] + chunk.delta_text
        assert chunk.finished and chunk.status == "finished"
        rid = chunk.request_id
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    metrics = engine.metrics
    peak = torch.cuda.max_memory_allocated()
    engine.release(rid)
    return record(params, tokens, text, elapsed, first, start, metrics, peak)


def record(params, tokens, text, elapsed, first, start, metrics, peak):
    if len(tokens) != params.max_new_tokens:
        raise RuntimeError("unexpected output length")
    if any(metrics[k] for k in ("worker_requests", "unfinished_requests", "kv_reserved_blocks")):
        raise RuntimeError("request resources not reclaimed")
    if metrics["kv_free_blocks"] != 64:
        raise RuntimeError("KV page leak")
    return {
        "elapsed_s": elapsed,
        "throughput_tok_s": len(tokens) / elapsed,
        "ttft_ms": (first - start) * 1000 if first else None,
        "generated_tokens": len(tokens),
        "output_sha256": digest(tokens),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "peak_allocated_bytes": peak,
        "metrics": {
            k: metrics[k]
            for k in (
                "worker_requests",
                "unfinished_requests",
                "kv_free_blocks",
                "kv_reserved_blocks",
                "retained_results",
                "runtime_retained_results",
            )
        },
    }


async def async_trial(engine, interface, params):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    first = None
    tokens, text = [], ""
    start = time.perf_counter()
    if interface == "async":
        async for chunk in engine.generate_stream(PROMPT, sampling_params=params):
            if first is None and chunk.token_ids:
                first = time.perf_counter()
            tokens[chunk.token_offset :] = chunk.token_ids
            text = text[: chunk.text_offset] + chunk.delta_text
        assert chunk.finished and chunk.status == "finished"
    else:
        app = GenerationService(engine)
        inbox = asyncio.Queue()
        await inbox.put(
            {
                "type": "http.request",
                "body": json.dumps(
                    {
                        "prompt": PROMPT,
                        "sampling": asdict(params),
                        "stream": True,
                    }
                ).encode(),
            }
        )
        final = None

        async def send(message):
            nonlocal first, text, final
            if message["type"] == "http.response.body":
                chunk = json.loads(message["body"])
                if first is None and chunk["token_ids"]:
                    first = time.perf_counter()
                tokens[chunk["token_offset"] :] = chunk["token_ids"]
                text = text[: chunk["text_offset"]] + chunk["delta_text"]
                final = chunk

        await app({"type": "http", "method": "POST", "path": "/generate"}, inbox.get, send)
        assert final["finished"] and final["status"] == "finished"
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    return record(params, tokens, text, elapsed, first, start, await engine.metrics(), peak)


async def benchmark(args):
    rows = []
    for mode in args.modes:
        for interface in args.interfaces:
            cfg = EngineArgs(
                model=args.model,
                device="cuda:0",
                num_blocks=64,
                max_completed_requests=4,
                context_length=2048,
                token_budget=1024,
                max_batch_size=4,
                **MODES[mode],
            )
            engine = (
                Engine.from_pretrained(cfg)
                if interface in ("offline", "stream")
                else await AsyncEngine.from_pretrained(cfg).start()
            )
            try:
                for policy in ("greedy", "filtered"):
                    params = SamplingParams(
                        args.output_tokens,
                        temperature=0.8 if policy == "filtered" else 0,
                        top_k=20 if policy == "filtered" else 0,
                        top_p=0.9 if policy == "filtered" else 1,
                        min_p=0.05 if policy == "filtered" else 0,
                        ignore_eos=True,
                        seed=17,
                    )

                    async def trial(engine=engine, interface=interface, params=params):
                        return (
                            sync_trial(engine, interface, params)
                            if interface in ("offline", "stream")
                            else await async_trial(engine, interface, params)
                        )

                    cold = await trial()
                    for _ in range(args.warmup):
                        await trial()
                    trials = [await trial() for _ in range(args.repeats)]
                    if len({t["output_sha256"] for t in [cold, *trials]}) != 1:
                        raise RuntimeError("unstable seeded output")
                    row = {
                        "mode": mode,
                        "interface": interface,
                        "policy": policy,
                        "sampling": asdict(params),
                        "cold": cold,
                        "trials": trials,
                        "median_throughput_tok_s": statistics.median(
                            t["throughput_tok_s"] for t in trials
                        ),
                        "median_elapsed_ms": statistics.median(
                            t["elapsed_s"] * 1000 for t in trials
                        ),
                    }
                    rows.append(row)
                    print(
                        mode,
                        interface,
                        policy,
                        round(row["median_throughput_tok_s"], 2),
                        flush=True,
                    )
            finally:
                if interface in ("offline", "stream"):
                    engine.close()
                else:
                    await engine.aclose()
            del trial, engine
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
    for row in rows:
        offline = next(
            r
            for r in rows
            if r["mode"] == row["mode"]
            and r["policy"] == row["policy"]
            and r["interface"] == "offline"
        )
        if row["trials"][0]["output_sha256"] != offline["trials"][0]["output_sha256"]:
            raise RuntimeError("interface output mismatch")
        if row["trials"][0]["text_sha256"] != offline["trials"][0]["text_sha256"]:
            raise RuntimeError("interface text mismatch")
        row["latency_overhead_vs_offline_percent"] = (
            row["median_elapsed_ms"] / offline["median_elapsed_ms"] - 1
        ) * 100
    result = {
        "config": vars(args),
        "source_sha256": source_hash(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hardware": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "measurement": "local Engine API and in-process ASGI; excludes network transport",
        "all_checks_passed": True,
        "records": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=["graph", "combined"])
    parser.add_argument(
        "--interfaces",
        nargs="+",
        default=["offline", "stream", "async", "asgi"],
        choices=["offline", "stream", "async", "asgi"],
    )
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.output_tokens <= 0 or args.warmup < 0 or args.repeats <= 0:
        parser.error("positive tokens/repeats and non-negative warmup required")
    if "offline" not in args.interfaces:
        parser.error("offline interface is required for matched comparison")
    asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
