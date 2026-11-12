"""Unified command-line entry point for single-device inference."""

from __future__ import annotations

import argparse
import json
import sys

from mango import __version__
from mango.engine import Engine, EngineArgs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mango", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--model", help="local model directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--prompt", default="请用一句话解释 KV Cache。")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--max-completed-requests", type=int, default=128)
    parser.add_argument("--prefix-backend", choices=["none", "hash", "radix"], default="none")
    parser.add_argument("--attention", choices=["sdpa", "flash"], default="sdpa")
    parser.add_argument("--fast-ops", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--compile-prefill", action="store_true")
    parser.add_argument("--async-decode", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _engine_args(args: argparse.Namespace) -> EngineArgs:
    return EngineArgs(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        max_batch_size=args.max_batch_size,
        context_length=args.context_length,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        attention_backend=args.attention,
        fast_ops=args.fast_ops,
        cuda_graph=args.cuda_graph,
        compile_prefill=args.compile_prefill,
        async_decode=args.async_decode,
        max_completed_requests=args.max_completed_requests,
        prefix_backend=args.prefix_backend,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.model:
        if argv is None and len(sys.argv) == 1:
            parser.print_help()
            return 0
        parser.error("--model is required for inference")
    engine = Engine.from_pretrained(_engine_args(args))
    try:
        output = engine.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        payload = {
            "request_id": output.request_id,
            "text": output.text,
            "token_ids": list(output.token_ids),
            "prompt_tokens": output.prompt_token_count,
            "status": output.status.value,
            "metrics": engine.metrics,
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(output.text)
            print(json.dumps(payload["metrics"], ensure_ascii=False))
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
