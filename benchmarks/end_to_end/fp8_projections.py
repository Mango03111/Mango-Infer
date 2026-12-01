"""Measure native Qwen3 FP8 Graph performance and compiled-Prefill consistency."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from mango.engine import Engine, EngineArgs

OUTPUT_TOKENS = 32


def request(engine, ids):
    runtime = engine.core.executor.runtime
    before = engine.metrics
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rid = engine.submit_tokens(ids, max_new_tokens=OUTPUT_TOKENS, temperature=0)
    first = None
    while engine.core.has_unfinished:
        for event in engine.step():
            if first is None and event.token_ids:
                first = perf_counter()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    output = engine.output(rid)
    if first is None or output.status.value != "finished" or len(output.token_ids) != OUTPUT_TOKENS:
        raise RuntimeError(f"Invalid benchmark completion: {output.status}")
    after = engine.metrics
    counters = {k: after[k] - before[k] for k in (
        "prefill_tokens", "decode_tokens", "graph_replays", "compiled_prefills",
    )}
    expected = {
        "prefill_tokens": len(ids), "decode_tokens": OUTPUT_TOKENS - 1,
        "graph_replays": OUTPUT_TOKENS - 1,
        "compiled_prefills": int(runtime.config.compile_prefill),
    }
    if counters != expected:
        raise RuntimeError(f"Invalid execution counters: {counters} != {expected}")
    result = {
        "tok_s": OUTPUT_TOKENS / elapsed,
        "ttft_ms": (first - start) * 1000,
        "seconds": elapsed,
        "peak_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "token_ids": list(output.token_ids),
        "counters": counters,
    }
    engine.release(rid)
    return result


def record(engine, rt, target, ids, teacher_ids):
    captured = {}
    scores = []
    teacher_gpu = torch.tensor(teacher_ids, device=rt.device, dtype=torch.long)

    def prefill(*args, **kwargs):
        hidden = target(*args, **kwargs)
        if captured:
            raise RuntimeError("Expected a single Prefill invocation per request")
        slots = args[2].reshape(-1).long()
        if slots.numel() != len(ids) or slots.min().item() < 0:
            raise RuntimeError("Unexpected active slots")
        captured["hidden"] = hidden.detach().cpu()
        captured["keys"] = rt.pool.key_cache.flatten(1, 2).index_select(1, slots).detach().cpu()
        captured["values"] = rt.pool.value_cache.flatten(1, 2).index_select(1, slots).detach().cpu()
        return hidden

    def sample(logits, sequences):
        if logits.shape[0] != 1 or len(sequences) != 1:
            raise RuntimeError("Expected batch 1")
        scores.append(logits.detach()[0].clone())
        index = len(scores) - 1
        return teacher_gpu[index:index+1]

    with patch.object(rt, "prefill_forward", prefill), patch.object(rt, "_sample", sample):
        row = request(engine, ids)
    if len(scores) != 32:
        raise RuntimeError("Unexpected number of samples")
    tokens = row["token_ids"]
    if tokens != teacher_ids:
        raise RuntimeError("Forced history differs")
    captured["logits"] = torch.stack(scores).float().cpu()
    captured["tokens"] = tokens
    for label in ("hidden", "keys", "values", "logits"):
        if label in captured and not torch.isfinite(captured[label]).all():
            raise RuntimeError(f"Nonfinite data in {label}")
    return captured

def metrics(left, right):
    a, b = left.float(), right.float()
    difference = a - b
    return {
        "exact": torch.equal(left, right),
        "differing_elements": int(torch.count_nonzero(difference)),
        "elements": difference.numel(),
        "max_abs": difference.abs().max().item(),
        "rel_l2": (difference.norm() / b.norm().clamp_min(1e-12)).item(),
    }

def layer_breakdown(left, right):
    values = [metrics(a, b) for a, b in zip(left, right, strict=True)]
    changed = [i for i, row in enumerate(values) if not row["exact"]]
    return {"first_different_layer_zero_indexed": changed[0] if changed else None,
            "different_layers": len(changed), "layers": values,
            "summary": metrics(left, right)}

def compare(compiled, eager, free_compiled, free_eager):
    c, e = compiled["logits"], eager["logits"]
    logits = [metrics(a, b) for a, b in zip(c, e, strict=True)]
    diff = [i for i, row in enumerate(logits) if not row["exact"]]
    free_diff = [i for i, (a, b) in enumerate(zip(free_compiled, free_eager, strict=True)) if a != b]
    return {
        "first_different_logit_step_zero_indexed": diff[0] if diff else None,
        "prefill_logit": logits[0],
        "max_decode_logit_rel_l2": max(x["rel_l2"] for x in logits[1:]),
        "max_logit_abs": max(x["max_abs"] for x in logits),
        "fixed_history_top1_agreement": int((c.argmax(-1) == e.argmax(-1)).sum()),
        "free_first_different_token_zero_indexed": free_diff[0] if free_diff else None,
        "free_token_agreement": len(free_eager)-len(free_diff),
        "hidden": metrics(compiled["hidden"], eager["hidden"]),
        "keys": layer_breakdown(compiled["keys"], eager["keys"]),
        "values": layer_breakdown(compiled["values"], eager["values"]),
        "logits_by_step": logits,
    }






def select_mode(runtime, stack, compiled, forward):
    config = replace(runtime.config, compile_prefill=compiled)
    stack.enter_context(patch.object(runtime, "config", config))
    stack.enter_context(patch.object(runtime, "prefill_forward", forward))


def benchmark(args):
    from contextlib import ExitStack

    workload = json.loads(args.workload.read_text())
    if not workload or any(len(p["prompt_ids"]) != 16 or len(p["teacher"]) != OUTPUT_TOKENS
                           for p in workload.values()):
        raise ValueError("workload must provide 16 input and 32 fixed history IDs per prompt")
    if args.rounding:
        from torch._inductor import config

        config.emulate_precision_casts = True
    options = {"experimental_fp8": True} if args.experimental_fp8 else {}
    start = perf_counter()
    with closing(Engine.from_pretrained(EngineArgs(
        model=args.model, device="cuda:0", dtype="bfloat16",
        quantization=args.quantization, context_length=512, block_size=256,
        num_blocks=4, token_budget=512, max_batch_size=1, attention_backend="flash",
        cuda_graph=True, gpu_metadata=False, compile_prefill=args.compare_compile, **options,
    ))) as engine:
        torch.cuda.synchronize()
        load_seconds = perf_counter() - start
        runtime = engine.core.executor.runtime
        runtime.eos = set()
        modes = {"graph":runtime.model}
        if args.compare_compile:
            modes["combined"] = runtime.prefill_forward
        timed = {m:{"blocks":[]} for m in modes}
        snapshots = {m:{} for m in modes}
        ids = next(iter(workload.values()))["prompt_ids"]

        def run(mode, prompt):
            with ExitStack() as stack:
                select_mode(runtime, stack, mode == "combined", modes[mode])
                return request(engine, prompt)

        for mode in modes:
            timed[mode]["first"] = run(mode, ids)
            for _ in range(args.warmup):
                run(mode, ids)
        for order in (tuple(modes), tuple(reversed(modes))):
            samples = {m:[] for m in modes}
            for _ in range(args.repeats):
                for mode in order:
                    samples[mode].append(run(mode, ids))
            for mode in modes:
                timed[mode]["blocks"].append(samples[mode])
        for mode, result in timed.items():
            samples = [s for block in result["blocks"] for s in block]
            result["summary"] = {
                "tok_s":median(r["tok_s"] for r in samples),
                "ttft_ms":median(r["ttft_ms"] for r in samples),
                "peak_mib":max(r["peak_mib"] for r in samples),
                "blocks_tok_s":[median(r["tok_s"] for r in block) for block in result["blocks"]],
            }
        for label, prompt in workload.items():
            for mode, forward in modes.items():
                with ExitStack() as stack:
                    select_mode(runtime, stack, mode == "combined", forward)
                    free = request(engine, prompt["prompt_ids"])["token_ids"]
                    snapshot = record(engine, runtime, forward, prompt["prompt_ids"], prompt["teacher"])
                snapshot["free"] = free
                snapshot["ids"] = prompt["prompt_ids"]
                if prompt["prompt_ids"] == ids:
                    for block in timed[mode]["blocks"]:
                        assert all(sample["token_ids"] == free for sample in block)
                snapshots[mode][label] = snapshot
    numeric = {}
    graph = snapshots["graph"]
    if "combined" in snapshots:
        numeric["graph_vs_combined"] = compare_snapshots(graph, snapshots["combined"])
    if args.against is not None:
        reference = torch.load(args.against, map_location="cpu", weights_only=True)["graph"]
        numeric["reference_vs_graph"] = compare_snapshots(reference, graph)
    if args.snapshots is not None:
        args.snapshots.parent.mkdir(parents=True, exist_ok=True)
        torch.save(snapshots, args.snapshots)
    result = {
        "load_seconds":load_seconds, "gpu":torch.cuda.get_device_name(),
        "torch":torch.__version__, "experimental_fp8":args.experimental_fp8,
        "quantization":args.quantization, "rounding":args.rounding, "performance":timed,
        "numeric":numeric, "workload":workload,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for mode, result in timed.items():
        summary = result["summary"]
        print(f"{mode}: {summary['tok_s']:.2f} tok/s, TTFT {summary['ttft_ms']:.2f} ms")


def compare_snapshots(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError("comparison workloads differ")
    comparisons = {}
    for label, left in reference.items():
        right = actual[label]
        if left["ids"] != right["ids"] or left["tokens"] != right["tokens"]:
            raise ValueError("comparison token histories differ")
        comparisons[label] = compare(right, left, right["free"], left["free"])
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--quantization", choices=("auto","none"), default="auto")
    parser.add_argument("--experimental-fp8", action="store_true")
    parser.add_argument("--compare-compile", action="store_true")
    parser.add_argument("--rounding", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0 or (args.rounding and not args.compare_compile):
        parser.error("invalid warmup, repeats or rounding options")
    benchmark(args)


if __name__ == "__main__":
    main()
