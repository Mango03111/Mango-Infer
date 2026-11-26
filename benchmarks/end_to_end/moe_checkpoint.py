"""Validate and benchmark a local Qwen3-MoE BF16 checkpoint on one GPU."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from execution import source_hash, trial

from mango.compute import ModelRunner
from mango.compute.runtime import RuntimeConfig
from mango.control import PriorityPolicy, Scheduler
from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker
from mango.models import ModelConfig, Tokenizer
from mango.sampling import SamplingParams

FLASH = {"attention_backend": "flash"}
FAST = {**FLASH, "fast_ops": True}
ASYNC = {**FAST, "async_decode": True}
COMPILED = {**FAST, "compile_prefill": True}
GRAPH = {**FAST, "cuda_graph": True}
PRESSURE = {"num_blocks": 2, "max_batch_size": 1, "kv_policy": "dynamic"}
MODES = {
    "eager": {},
    "sdpa-fast": {"fast_ops": True},
    "flash": FLASH,
    "fast": FAST,
    "no-fused-norm-rope": {**FAST, "fused_norm_rope": False},
    "no-fused-add-norm": {**FAST, "fused_add_norm": False},
    "async": ASYNC,
    "compile": COMPILED,
    "compile-async": {**COMPILED, "async_decode": True},
    "triton": {**FAST, "moe_decode_backend": "triton"},
    "graph-no-gpu-metadata": {**GRAPH, "gpu_metadata": False},
    "graph": GRAPH,
    "graph-async": {**GRAPH, "async_decode": True},
    "combined": {**GRAPH, "compile_prefill": True, "async_decode": True},
    "hash": {**FAST, "prefix_backend": "hash"},
    "radix": {**FAST, "prefix_backend": "radix"},
    "auto-dynamic": {**FAST, "num_blocks": None, "kv_policy": "dynamic"},
    "auto-graph": {**GRAPH, "num_blocks": None, "kv_policy": "dynamic"},
    "pressure": {**FAST, **PRESSURE},
    "pressure-graph": {**GRAPH, **PRESSURE, "async_decode": True},
}


@torch.inference_mode()
def compare_reference(engine):
    """Use exact same positions and force the same Decode input for logit comparison."""
    runtime = engine.core.executor.runtime
    reference = runtime.runner
    prompt = engine.encode_chat(
        [{"role": "user", "content": "用一句话介绍太阳系。"}], enable_thinking=False
    )
    request = runtime.add_request(prompt, max_new_tokens=2, ignore_eos=True)
    samples = []
    sample = runtime._sample

    def record(logits, requests):
        samples.append(logits[0].float().cpu())
        return sample(logits, requests)

    runtime._sample = record
    try:
        runtime.run()
    finally:
        runtime._sample = sample
    if request.finish_reason != "length" or len(samples) != 2:
        raise RuntimeError("reference workload did not finish with two sampled positions")
    if runtime.pool.manager.free_blocks != runtime.config.num_blocks:
        raise RuntimeError("reference workload left KV pages in use")
    result = []
    for phase, actual, tokens in zip(
        ("prefill", "decode"), samples, (prompt, (*prompt, request.generated_ids[0])), strict=True
    ):
        expected = reference.forward(torch.tensor([tokens]), use_cache=False).logits[0, -1]
        expected = expected.float().cpu()
        error = actual - expected
        result.append(
            {
                "phase": phase,
                "max_abs_error": error.abs().max().item(),
                "mean_abs_error": error.abs().mean().item(),
                "relative_l2_error": (error.norm() / expected.norm()).item(),
                "actual_top1": actual.argmax().item(),
                "reference_top1": expected.argmax().item(),
            }
        )
    return {"prompt_tokens": len(prompt), "generated_ids": request.generated_ids, "logits": result}


def run_case(engine, mode, args):
    runtime = engine.core.executor.runtime
    if mode in {"pressure", "pressure-graph"}:
        return run_pressure(engine, args)
    if mode == "eager" and args.reference:
        reference = compare_reference(engine)
    else:
        reference = None
    if mode in {"hash", "radix"}:
        shapes = [(max(args.prompt_lengths), 1, "single")]
        if shapes[0][0] <= runtime.config.block_size:
            raise ValueError("prefix measurement requires a prompt longer than one block")
    else:
        shapes = [
            (length, batch, scenario)
            for length in args.prompt_lengths
            for batch in args.batch_sizes
            for scenario in (["single"] if batch == 1 else args.scenarios)
        ]
    records = []
    consistent = True
    cold_captures = {}
    decode_graph = runtime._decode_graph

    def time_capture(tensors, max_key):
        batch = tensors[0].numel()
        if batch in runtime._graphs:
            return decode_graph(tensors, max_key)
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = decode_graph(tensors, max_key)
        torch.cuda.synchronize()
        cold_captures[batch] = (time.perf_counter() - start) * 1000
        return output

    if runtime.config.cuda_graph:
        runtime._decode_graph = time_capture

    def measure(length, batch, scenario):
        before = engine.metrics
        sample = trial(engine, length, batch, args.output_tokens, scenario, include_token_ids=True)
        after = engine.metrics
        for counter in (
            "prefix_hit_tokens", "saved_prefill_tokens", "preemptions", "graph_eager_fallbacks",
        ):
            sample["counters"][counter] = after[counter] - before[counter]
        if (
            engine.core.has_unfinished
            or runtime.requests
            or runtime._reserved
            or after["retained_results"]
            or after["runtime_retained_results"]
            or sample["counters"]["completed_requests"] != batch
        ):
            raise RuntimeError("trial left live requests, results or reserved KV pages")
        sample["kv_free_blocks_after_release"] = after["kv_free_blocks"]
        return sample

    for length, batch, scenario in shapes:
        print(f"  {length} input tokens, batch {batch}, {scenario}", flush=True)
        torch.cuda.synchronize()
        cold = measure(length, batch, scenario)
        for _ in range(args.warmup):
            measure(length, batch, scenario)
        repeats = [measure(length, batch, scenario) for _ in range(args.repeats)]
        runtime.clear_prefix_cache()
        if (
            engine.core.has_unfinished
            or runtime.requests
            or runtime._reserved
            or runtime.pool.manager.free_blocks != runtime.config.num_blocks
        ):
            raise RuntimeError("request completion left live requests or KV pages")
        repeat_match = all(item["output_sha256"] == cold["output_sha256"] for item in repeats)
        consistent &= repeat_match
        if mode in {"hash", "radix"} and not all(
            item["counters"]["prefix_hit_tokens"]
            == (length - 1) // runtime.config.block_size * runtime.config.block_size
            for item in repeats
        ):
            raise RuntimeError("repeat workload did not reuse the expected full prefix page")
        records.append(
            {
                "prompt_tokens": length,
                "batch": batch,
                "scenario": scenario,
                "repeat_match": repeat_match,
                "first": cold,
                "repeats": repeats,
            }
        )
    return {
        "status": "ok" if consistent else "inconsistent",
        "reference": reference,
        "config": asdict(runtime.config),
        "resolved_moe_decode_backend": runtime.moe_decode_backend,
        "cold_capture_ms_by_batch": cold_captures,
        "workloads": records,
    }


def run_pressure(engine, args):
    runtime = engine.core.executor.runtime
    start = time.perf_counter()
    low = engine.submit_tokens([11, 28, 45, 62], max_new_tokens=4, priority=0)
    engine.step()
    if runtime.config.cuda_graph:
        engine.step()
    high = engine.submit_tokens([13, 30, 47, 64], max_new_tokens=4, priority=10)
    engine.run(max_steps=128)
    outputs = [engine.output(request_id) for request_id in (low, high)]
    if any(output.status.value != "finished" or len(output.token_ids) != 4 for output in outputs):
        raise RuntimeError("request failed to finish after priority preemption")
    counters = {
        name: runtime.stats[name]
        for name in (
            "preemptions",
            "resumed_requests",
            "recomputed_tokens",
            "kv_high_water_blocks",
            "graph_replays",
            "gpu_metadata_updates",
        )
    }
    if any(counters[name] < 1 for name in ("preemptions", "resumed_requests", "recomputed_tokens")):
        raise RuntimeError("bounded KV workload did not exercise preemption and recomputation")
    for request_id in (low, high):
        engine.release(request_id)
    torch.cuda.synchronize()
    resident_before = torch.cuda.memory_allocated()
    start_stress = time.perf_counter()
    output_ids = []
    for _ in range(args.stress_requests):
        request_id = engine.submit_tokens(
            [4, 19, 64], sampling_params=SamplingParams(max_new_tokens=4, ignore_eos=True)
        )
        engine.wait(request_id, max_steps=32)
        output = engine.output(request_id)
        if output.status.value != "finished" or len(output.token_ids) != 4:
            raise RuntimeError("repeated request failed to finish")
        output_ids.append(output.token_ids)
        engine.release(request_id)
    torch.cuda.synchronize()
    resident_after = torch.cuda.memory_allocated()
    gauges = {
        name: engine.metrics[name]
        for name in (
            "unfinished_requests",
            "retained_results",
            "kv_free_blocks",
            "kv_reserved_blocks",
        )
    }
    if (
        engine.core.has_unfinished
        or gauges["kv_free_blocks"] != runtime.config.num_blocks
        or gauges["kv_reserved_blocks"]
        or gauges["retained_results"]
    ):
        raise RuntimeError("pressure workload left live requests, results or KV pages")
    return {
        "status": "ok" if len(set(output_ids)) <= 1 else "inconsistent",
        "config": asdict(runtime.config),
        "counters": counters,
        "gauges": gauges,
        "seconds": time.perf_counter() - start,
        "stress": {
            "requests": args.stress_requests,
            "seconds": time.perf_counter() - start_stress,
            "resident_before_bytes": resident_before,
            "resident_after_bytes": resident_after,
            "unique_outputs": len(set(output_ids)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[32, 272])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument(
        "--scenarios", nargs="+", choices=("batch", "staggered"), default=["batch", "staggered"]
    )
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--stress-requests", type=int, default=32)
    args = parser.parse_args()
    if (
        min(*args.prompt_lengths, *args.batch_sizes, args.repeats, args.token_budget) <= 0
        or args.output_tokens < 2
        or args.warmup < 0
        or args.stress_requests < 1
    ):
        parser.error("positive lengths, batches and repeats, at least two output tokens required")
    max_request_tokens = max(args.prompt_lengths) + args.output_tokens
    if max_request_tokens > args.context_length:
        parser.error("prompt length plus output tokens must fit --context-length")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("select exactly one BF16-capable CUDA device")
    model_config = ModelConfig(args.model, dtype="bfloat16", quantization="none")
    if model_config.model_type != "qwen3_moe":
        parser.error("the workload requires a Qwen3-MoE checkpoint")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    runner = ModelRunner.from_pretrained(model_config, device="cuda:0")
    tokenizer = Tokenizer.from_pretrained(args.model)
    torch.cuda.synchronize()
    report = {
        "model": Path(args.model).resolve().name,
        "model_config_sha256": hashlib.sha256(
            (model_config.model_path / "config.json").read_bytes()
        ).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "triton")
        },
        "torch_num_threads": torch.get_num_threads(),
        "source_sha256": source_hash(),
        "load_seconds": time.perf_counter() - start,
        "load_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "load_resident_allocated_bytes": torch.cuda.memory_allocated(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "output_tokens": args.output_tokens,
        "modes": {},
    }
    config = RuntimeConfig(
        context_length=args.context_length,
        token_budget=args.token_budget,
        max_batch_size=max(args.batch_sizes),
    )
    pages_per_request = math.ceil(max_request_tokens / config.block_size)
    config = replace(config, num_blocks=max(16, pages_per_request * config.max_batch_size))
    for mode in args.modes:
        engine = None
        print(f"Testing {mode}", flush=True)
        try:
            worker = SingleGPUWorker.from_runner(
                runner, replace(config, **MODES[mode]), tokenizer=tokenizer
            )
            scheduler = (
                Scheduler(policy=PriorityPolicy())
                if mode in {"pressure", "pressure-graph"} else None
            )
            engine = Engine(EngineArgs(args.model), core=EngineCore(worker, scheduler))
            worker.runtime.eos = set()
            report["modes"][mode] = run_case(engine, mode, args)
        except (RuntimeError, ValueError, ImportError) as exc:
            report["modes"][mode] = {
                "status": "failed",
                "type": type(exc).__name__,
                "error": str(exc),
            }
        finally:
            if engine is not None:
                engine.close()
                del engine, worker
            gc.collect()
            torch.cuda.empty_cache()
        print(f"{mode}: {report['modes'][mode]['status']}", flush=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
