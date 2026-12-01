"""Resolve model capabilities before starting workers or reading weights."""

from __future__ import annotations

import torch

from mango.compute.runtime import RuntimeConfig
from mango.engine.engine_args import EngineArgs
from mango.models import ModelConfig, ModelRegistry
from mango.models.interfaces import ModelAdapter
from mango.quantization.fp8 import (
    checkpoint_quantization,
    resolve_quantization,
    validate_quantization_device,
)


def runtime_config_from_args(args: EngineArgs) -> RuntimeConfig:
    return RuntimeConfig(
        context_length=args.context_length,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        max_batch_size=args.max_batch_size,
        token_budget=args.token_budget,
        attention_backend=args.attention_backend,
        fast_ops=args.fast_ops,
        gpu_metadata=args.gpu_metadata,
        fused_norm_rope=args.fused_norm_rope,
        fused_add_norm=args.fused_add_norm,
        compile_prefill=args.compile_prefill,
        cuda_graph=args.cuda_graph,
        moe_decode_backend=args.moe_decode_backend,
        experimental_fp8=args.experimental_fp8,
        async_decode=args.async_decode,
        max_completed_requests=args.max_completed_requests,
        prefix_backend=args.prefix_backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
        memory_reserve_mb=args.memory_reserve_mb,
        kv_policy=args.kv_policy,
        capacity_action=args.capacity_action,
        max_wait_seconds=args.max_wait_seconds,
        request_timeout_seconds=args.request_timeout_seconds,
    )


def validate_model_launch(
    config: RuntimeConfig,
    model: ModelConfig,
    devices: tuple[torch.device, ...],
    *,
    distributed: bool = False,
    online_dp: bool = False,
) -> tuple[ModelAdapter, str | None]:
    architecture = ModelRegistry().resolve_architecture(model.model_type, model.architectures)
    if config.context_length > model.max_position_embeddings:
        raise ValueError("context_length exceeds model maximum")

    checkpoint_method = checkpoint_quantization(model.hf_config)
    method = resolve_quantization(checkpoint_method, model.quantization)
    if online_dp and (method is not None or checkpoint_method is not None):
        raise ValueError("online data parallelism requires an unquantized checkpoint")
    if method == "fp8" and not architecture.supports_fp8:
        detail = "MoE expert execution" if model.is_moe else model.model_type
        raise ValueError(f"fine-grained FP8 {detail} is not implemented yet")
    if method == "fp8" and distributed:
        raise ValueError("quantized execution currently supports single-GPU mode only")
    if config.experimental_fp8 and (method != "fp8" or model.model_type != "qwen3"):
        raise ValueError("experimental FP8 requires a dense Qwen3 model using FP8")

    adapter = architecture.load_adapter()
    adapter.validate_config(model)
    adapter.validate_runtime(config)
    for device in devices:
        validate_quantization_device(method, device)
        if config.experimental_fp8 and torch.cuda.get_device_capability(device) != (8, 9):
            raise ValueError("experimental FP8 requires an SM89 CUDA device")
        adapter.resolve_decode_backend(
            model, device, backend=config.moe_decode_backend,
            cuda_graph=config.cuda_graph, distributed=distributed,
        )
        if device.type != "cuda":
            if config.attention_backend == "flash":
                raise ValueError("FlashAttention requires CUDA")
            if config.async_decode or config.fast_ops:
                raise ValueError("graph, async decode and fast ops require CUDA")
    return adapter, checkpoint_method
