"""Benchmark the readable local MoE block before fused kernels are added."""

from __future__ import annotations

import argparse
import json
import time

import torch
from transformers import Qwen3MoeConfig

from mango.compute.layers.moe import SparseMoEBlock, expert_load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--intermediate-size", type=int, default=512)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    config = Qwen3MoeConfig(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size * 2,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=args.hidden_size // 8,
        moe_intermediate_size=args.intermediate_size,
        num_experts=args.experts,
        num_experts_per_tok=args.top_k,
        vocab_size=256,
    )
    block = SparseMoEBlock(config).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32).eval()
    hidden = torch.randn(
        args.tokens,
        args.hidden_size,
        device=device,
        dtype=next(block.parameters()).dtype,
    )
    with torch.inference_mode():
        for _ in range(args.warmup):
            block(hidden)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(args.repeats):
            block(hidden)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = {
        "device": str(device),
        "tokens": args.tokens,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "num_experts": args.experts,
        "top_k": args.top_k,
        "repeats": args.repeats,
        "elapsed_seconds": elapsed,
        "block_calls_per_second": args.repeats / elapsed,
        "tokens_per_second": args.tokens * args.repeats / elapsed,
    }
    with torch.inference_mode():
        load = expert_load(block.route(hidden).expert_ids, args.experts)
    result["expert_load"] = load.cpu().tolist()
    if device.type == "cuda":
        result["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
