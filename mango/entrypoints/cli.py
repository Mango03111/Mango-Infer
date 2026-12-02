"""Unified command-line entry point for single-device inference."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import closing

from mango import __version__
from mango.engine import Engine, EngineArgs, SamplingParams
from mango.engine.stream import StreamCoalescer
from mango.entrypoints.launch import (
    LaunchParser,
    add_capability_diagnostics,
    parse_num_blocks,
)
from mango.entrypoints.streaming import TextRenderer, TextRewriteError, encode_event


def build_parser() -> LaunchParser:
    parser = LaunchParser(prog="mango", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--model", help="local model directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto"
    )
    parser.add_argument(
        "--quantization", choices=["auto", "none", "fp8", "nvfp4"], default="auto",
        help="quantization backend; auto reads checkpoint metadata",
    )
    parser.add_argument(
        "--experimental-fp8", action="store_true",
        help="enable the experimental SM89 Qwen3 FP8 projection kernels",
    )
    parser.add_argument("--prompt", default="请用一句话解释 KV Cache。")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--ignore-eos", action="store_true", default=False)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stream", action="store_true", default=False, help="stream generation updates")
    parser.add_argument(
        "--stream-format", choices=["text", "jsonl", "legacy-jsonl"], default="legacy-jsonl",
        help="text for terminals, versioned jsonl, or compatible legacy-jsonl (default)",
    )
    parser.add_argument("--stream-interval", type=int, default=1, help="tokens per update after first")
    parser.add_runtime_alias("max-batch-size", "max-num-seqs", type=int, default=1)
    parser.add_runtime_alias("context-length", "max-model-len", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-blocks", type=parse_num_blocks, default=32)
    parser.add_runtime_alias("token-budget", "max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-completed-requests", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--memory-reserve-mb", type=float, default=512)
    parser.add_argument("--kv-policy", choices=["reserved", "dynamic"], default="reserved")
    parser.add_argument(
        "--capacity-action", choices=["queue", "reject", "preempt"], default="preempt"
    )
    parser.add_argument("--max-wait-seconds", type=float)
    parser.add_argument("--request-timeout-seconds", type=float)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--distributed-backend", choices=["auto", "nccl", "gloo", "hccl"], default="auto")
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_prefix_caching_alias()
    parser.add_argument("--attention", choices=["sdpa", "flash"], default="sdpa")
    parser.add_argument(
        "--moe-decode-backend", choices=["auto", "torch", "triton"], default="auto",
        help="MoE expert backend for Decode; auto uses Triton with CUDA Graph",
    )
    for name in ("fast-ops", "cuda-graph", "compile-prefill", "async-decode"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=False)
    for name in ("gpu-metadata", "fused-norm-rope", "fused-add-norm"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--json", action="store_true", dest="as_json", default=False)
    add_capability_diagnostics(parser)
    return parser


def _engine_args(args: argparse.Namespace) -> EngineArgs:
    return EngineArgs(
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        quantization=args.quantization,
        experimental_fp8=args.experimental_fp8,
        max_batch_size=args.max_batch_size,
        context_length=args.context_length,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        attention_backend=args.attention,
        fast_ops=args.fast_ops,
        gpu_metadata=args.gpu_metadata,
        fused_norm_rope=args.fused_norm_rope,
        fused_add_norm=args.fused_add_norm,
        cuda_graph=args.cuda_graph,
        moe_decode_backend=args.moe_decode_backend,
        compile_prefill=args.compile_prefill,
        async_decode=args.async_decode,
        max_completed_requests=args.max_completed_requests,
        prefix_backend=args.prefix_backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
        memory_reserve_mb=args.memory_reserve_mb,
        kv_policy=args.kv_policy,
        capacity_action=args.capacity_action,
        max_wait_seconds=args.max_wait_seconds,
        request_timeout_seconds=args.request_timeout_seconds,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        data_parallel_size=args.data_parallel_size,
        distributed_backend=args.distributed_backend,
        master_addr=args.master_addr,
        master_port=args.master_port,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, _sources = parser.resolve(argv)
    if not args.model:
        if argv is None and len(sys.argv) == 1:
            parser.print_help()
            return 0
        parser.error("--model is required for inference")
    if args.stream_interval < 1:
        parser.error("--stream-interval must be positive")
    if args.stream and args.as_json:
        parser.error("--json and --stream are mutually exclusive")
    try:
        sampling = SamplingParams(
            args.max_new_tokens,
            args.temperature,
            args.top_k,
            args.top_p,
            args.min_p,
            args.ignore_eos,
            args.seed,
        )
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    try:
        engine_args = _engine_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    engine = Engine.from_pretrained(engine_args)
    try:
        if args.stream:
            coalescer = StreamCoalescer(args.stream_interval)
            renderer = TextRenderer(sys.stdout)
            with closing(engine.generate_stream(args.prompt, sampling_params=sampling)) as stream:
                for update in stream:
                    chunk = coalescer.push(update)
                    if chunk is None:
                        continue
                    if args.stream_format == "text":
                        renderer.update(chunk.text, finished=chunk.finished)
                    else:
                        format = "legacy" if args.stream_format == "legacy-jsonl" else "delta"
                        sys.stdout.write(encode_event(chunk, format=format))
                        sys.stdout.flush()
                    if chunk.finished and chunk.status != "finished":
                        print(
                            f"generation ended: {chunk.finish_reason}: {chunk.error}",
                            file=sys.stderr,
                        )
                        return 1
            return 0
        output = engine.generate(
            args.prompt,
            sampling_params=sampling,
        )
        payload = {
            "request_id": output.request_id,
            "text": output.text,
            "token_ids": list(output.token_ids),
            "prompt_tokens": output.prompt_token_count,
            "status": output.status.value,
            "error": output.error,
            "finish_reason": output.finish_reason,
            "metrics": engine.metrics,
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(output.text)
            print(json.dumps(payload["metrics"], ensure_ascii=False))
    except TextRewriteError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
