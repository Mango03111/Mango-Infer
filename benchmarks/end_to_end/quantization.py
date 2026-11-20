"""Compare a dense checkpoint with a pre-quantized FP8 checkpoint."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from mango.engine import Engine, EngineArgs


def run_model(args, model: str, quantization: str) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    engine = Engine.from_pretrained(
        EngineArgs(
            model=model,
            device=args.device,
            dtype=args.dtype,
            quantization=quantization,
            context_length=args.context_length,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            token_budget=args.token_budget,
            max_batch_size=1,
            attention_backend="flash" if args.cuda_graph or args.compile_prefill else "sdpa",
            fast_ops=args.fast_ops,
            cuda_graph=args.cuda_graph,
            compile_prefill=args.compile_prefill,
        )
    )
    runtime = engine.core.executor.runtime
    runtime.eos = set()
    torch.cuda.synchronize(torch.device(args.device))
    load_seconds = time.perf_counter() - load_start
    resident_bytes = torch.cuda.memory_allocated()
    load_peak_bytes = torch.cuda.max_memory_allocated()
    runner = runtime.runner
    prompt_ids = engine.encode_chat([{"role": "user", "content": args.prompt}])
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=runner.device)
    try:
        captured = {}
        q_proj = runner.model.model.layers[0].self_attn.q_proj

        def capture_q_proj(_module, _inputs, output):
            captured["q_proj"] = output.detach().float().cpu()

        hook = q_proj.register_forward_hook(capture_q_proj)
        with torch.inference_mode():
            logits = runner.forward(input_ids, use_cache=False).logits[0, -1].float().cpu()
        hook.remove()
        for _ in range(args.warmup):
            _generate_once(engine, args)
        torch.cuda.reset_peak_memory_stats()
        samples = [_generate_once(engine, args) for _ in range(args.repeats)]
        result, _elapsed = samples[-1]
        token_hash = hashlib.sha256(
            b"".join(token.to_bytes(4, "little") for token in result.token_ids)
        ).hexdigest()
        return {
            "model": model,
            "quantization": quantization,
            "load_seconds": load_seconds,
            "resident_bytes_after_load": resident_bytes,
            "peak_bytes_during_load": load_peak_bytes,
            "peak_bytes_during_generation": torch.cuda.max_memory_allocated(),
            "throughput_tokens_per_second_median": statistics.median(
                len(output.token_ids) / duration for output, duration in samples
            ),
            "generation_seconds": [duration for _, duration in samples],
            "prompt_tokens": len(prompt_ids),
            "output_tokens": len(result.token_ids),
            "output_token_ids": list(result.token_ids),
            "output_token_sha256": token_hash,
            "last_logits": logits,
            "first_q_proj_output": captured["q_proj"],
        }
    finally:
        engine.close()
        del engine, runtime, runner
        gc.collect()
        torch.cuda.empty_cache()


def _generate_once(engine, args):
    torch.cuda.synchronize(torch.device(args.device))
    start = time.perf_counter()
    result = engine.generate(
        args.prompt,
        max_new_tokens=args.output_tokens,
        temperature=0,
    )
    torch.cuda.synchronize(torch.device(args.device))
    elapsed = time.perf_counter() - start
    if len(result.token_ids) != args.output_tokens:
        raise RuntimeError(
            f"expected {args.output_tokens} generated tokens, got {len(result.token_ids)}"
        )
    return result, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="BF16/FP16 source checkpoint")
    parser.add_argument("--fp8-model", required=True, help="fine-grained FP8 checkpoint")
    parser.add_argument(
        "--online-fp8", action="store_true", help="also quantize the source weights during loading"
    )
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--fast-ops", action="store_true")
    parser.add_argument("--compile-prefill", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    parser.add_argument("--prompt", default="用两句话解释 KV Cache。")
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.output_tokens <= 0 or args.repeats <= 0 or args.warmup < 0:
        parser.error("output tokens and repeats must be positive; warmup must be non-negative")
    if not torch.cuda.is_available():
        parser.error("the FP8 comparison requires CUDA")

    baseline = run_model(args, args.model, "none")
    fp8 = run_model(args, args.fp8_model, "auto")
    online_fp8 = run_model(args, args.model, "fp8") if args.online_fp8 else None

    def compare(quantized):
        baseline_logits = baseline["last_logits"]
        quantized_logits = quantized["last_logits"]
        abs_error = (baseline_logits - quantized_logits).abs()
        q_proj_error = (
            baseline["first_q_proj_output"] - quantized["first_q_proj_output"]
        ).abs()
        q_proj_relative_l2 = torch.linalg.vector_norm(q_proj_error) / torch.linalg.vector_norm(
            baseline["first_q_proj_output"]
        ).clamp_min(1.0e-12)
        baseline_tokens = baseline["output_token_ids"]
        quantized_tokens = quantized["output_token_ids"]
        matching_tokens = sum(left == right for left, right in zip(baseline_tokens, quantized_tokens))
        return {
            "throughput_ratio": quantized["throughput_tokens_per_second_median"]
            / baseline["throughput_tokens_per_second_median"],
            "resident_memory_ratio": quantized["resident_bytes_after_load"]
            / baseline["resident_bytes_after_load"],
            "last_logit_max_abs_error": abs_error.max().item(),
            "last_logit_mean_abs_error": abs_error.mean().item(),
            "last_logit_relative_l2_error": (
                torch.linalg.vector_norm(baseline_logits - quantized_logits)
                / torch.linalg.vector_norm(baseline_logits).clamp_min(1.0e-12)
            ).item(),
            "last_logit_top1_match": int(baseline_logits.argmax() == quantized_logits.argmax()),
            "output_token_match_fraction": matching_tokens / len(baseline_tokens),
            "first_q_proj_max_abs_error": q_proj_error.max().item(),
            "first_q_proj_mean_abs_error": q_proj_error.mean().item(),
            "first_q_proj_relative_l2_error": q_proj_relative_l2.item(),
        }

    fp8_comparison = compare(fp8)
    if online_fp8 is not None:
        online_fp8_comparison = compare(online_fp8)
    else:
        online_fp8_comparison = None
    for record in (baseline, fp8, online_fp8):
        if record is not None:
            record.pop("last_logits")
            record.pop("first_q_proj_output")
    report = {
        "hardware": torch.cuda.get_device_name(torch.device(args.device)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "settings": vars(args),
        "baseline": baseline,
        "fp8": fp8,
        "fp8_comparison": fp8_comparison,
        "online_fp8": online_fp8,
        "online_fp8_comparison": online_fp8_comparison,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
