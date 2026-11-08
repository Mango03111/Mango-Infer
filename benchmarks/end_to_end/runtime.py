"""Reproducible reference/native comparison with equal token workloads."""

import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import time
from functools import partial
from pathlib import Path

import torch
from transformers.generation.streamers import BaseStreamer

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.models import Tokenizer

MODES = {
    "native-sdpa": {},
    "native-flash": {"attention_backend": "flash"},
    "native-fast": {"attention_backend": "flash", "fast_ops": True},
    "native-graph": {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
    "native-compile": {"attention_backend": "flash", "fast_ops": True, "compile_prefill": True},
    "native-combined": {
        "attention_backend": "flash",
        "fast_ops": True,
        "cuda_graph": True,
        "compile_prefill": True,
        "async_decode": True,
    },
}


class TimingStreamer(BaseStreamer):
    def __init__(self):
        self.skip_prompt = True
        self.first_at = None

    def put(self, value):
        if self.skip_prompt:
            self.skip_prompt = False
        elif self.first_at is None:
            self.first_at = time.perf_counter()

    def end(self):
        pass


def metrics(start, first, finish, total_tokens, batch_size, outputs):
    return {
        "ttft_ms": 1000 * (first - start),
        "tpot_ms": 1000 * (finish - first) / max(1, total_tokens / batch_size - 1),
        "e2e_ms": 1000 * (finish - start),
        "output_tokens_per_second": total_tokens / (finish - start),
        "output_tokens": total_tokens,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "output_sha256": hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
    }


def run_reference(runner, prompts, output_tokens):
    ids = torch.tensor(prompts, dtype=torch.long, device=runner.device)
    generation = copy.deepcopy(runner.model.generation_config)
    generation.do_sample = False
    generation.eos_token_id = None
    generation.pad_token_id = 0
    generation.max_new_tokens = output_tokens
    streamer = TimingStreamer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = runner.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            generation_config=generation,
            streamer=streamer,
        )
    torch.cuda.synchronize()
    finish = time.perf_counter()
    tokens = outputs[:, ids.shape[1] :].tolist()
    return metrics(
        start, streamer.first_at, finish, sum(map(len, tokens)), len(prompts), tokens
    ), tokens


def run_native(runtime, prompts, output_tokens):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    requests = [
        runtime.add_request(ids, max_new_tokens=output_tokens, ignore_eos=True) for ids in prompts
    ]
    while runtime.has_unfinished():
        runtime.step()
    torch.cuda.synchronize()
    finish = time.perf_counter()
    tokens = [req.generated_ids for req in requests]
    first = min(req.first_token_at for req in requests)
    return metrics(start, first, finish, sum(map(len, tokens)), len(prompts), tokens), tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--modes", nargs="+", default=["reference", *MODES])
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1 or args.output_tokens < 2:
        parser.error("positive repeats/warmup and at least two output tokens required")
    if set(args.modes) - {"reference", *MODES}:
        parser.error("unknown mode")
    torch.manual_seed(17)
    runner = ModelRunner.from_pretrained(args.model, device="cuda:0")
    tokenizer = Tokenizer.from_pretrained(args.model)
    seed = tokenizer.encode(
        "请简要解释推理过程中如何复用之前计算的结果。", add_special_tokens=False
    )
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        revision = "unknown"
    source_files = sorted(Path("mango").rglob("*.py")) + [Path(__file__)]
    source_hash = hashlib.sha256()
    for path in source_files:
        source_hash.update(
            str(path.relative_to(Path.cwd()) if path.is_absolute() else path).encode()
        )
        source_hash.update(path.read_bytes())
    record = {
        "source_sha256": source_hash.hexdigest(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("transformers", "flash-attn", "flashinfer-python", "triton")
        },
        "hardware": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": str(next(runner.model.parameters()).dtype),
        "cuda": torch.version.cuda,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "revision": revision,
        "baseline_revision": "15cf43ff1c96ad155f564b605f733c9a3e36f166",
        "workload": "synthetic repeated tokens; uniform input lengths; EOS disabled",
        "config": vars(args),
        "results": [],
    }
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for length in args.prompt_lengths:
        for batch in args.batch_sizes:
            prompts = [
                (seed[row % len(seed) :] + seed * (length // len(seed) + 2))[:length]
                for row in range(batch)
            ]
            reference_tokens = None
            for mode in args.modes:
                print(f"Running {mode}, prompt={length}, batch={batch}", flush=True)
                setup_start = time.perf_counter()
                runtime = None
                if mode != "reference":
                    options = RuntimeConfig(
                        context_length=max(1024, length + args.output_tokens),
                        num_blocks=max(32, batch * ((length + args.output_tokens + 255) // 256)),
                        max_batch_size=batch,
                        token_budget=max(length * batch, 512),
                        **MODES[mode],
                    )
                    runtime = SingleGPURuntime(runner, options)
                setup_s = time.perf_counter() - setup_start
                run = (
                    (partial(run_reference, runner, prompts, args.output_tokens))
                    if runtime is None
                    else (partial(run_native, runtime, prompts, args.output_tokens))
                )
                warm_start = time.perf_counter()
                for _ in range(args.warmup):
                    run()
                warmup_s = time.perf_counter() - warm_start
                samples = []
                for _ in range(args.repeats):
                    measurement, tokens = run()
                    if mode == "reference":
                        reference_tokens = tokens
                    measurement["matches_reference"] = (
                        tokens == reference_tokens if reference_tokens is not None else None
                    )
                    samples.append(measurement)
                result = {
                    "mode": mode,
                    "prompt_tokens": length,
                    "batch_size": batch,
                    "setup_s": setup_s,
                    "warmup_s": warmup_s,
                    "samples": samples,
                    "median": {
                        key: statistics.median(s[key] for s in samples)
                        for key in (
                            "ttft_ms",
                            "tpot_ms",
                            "e2e_ms",
                            "output_tokens_per_second",
                            "peak_allocated_mib",
                        )
                    },
                    "runtime_config": vars(options) if runtime else None,
                    "runtime_stats": dict(runtime.stats) if runtime else None,
                }
                record["results"].append(result)
                output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
                print(json.dumps(result["median"]), flush=True)
                if runtime:
                    runtime.close()
                    del runtime
                # Release bound callables before collecting pools and graphs.
                del run
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
