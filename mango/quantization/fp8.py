"""Fine-grained FP8 checkpoint and execution support."""

from __future__ import annotations

from types import MethodType

import torch


def checkpoint_quantization(config) -> str | None:
    """Return the checkpoint quantization method declared by its config."""

    value = getattr(config, "quantization_config", None)
    if value is None:
        return None
    if hasattr(value, "quant_method"):
        value = value.to_dict() if hasattr(value, "to_dict") else vars(value)
    if not isinstance(value, dict):
        raise TypeError("model quantization_config must be an object")
    method = value.get("quant_method")
    if not isinstance(method, str) or not method:
        raise ValueError("model quantization_config is missing quant_method")
    return method.lower()


def resolve_quantization(method: str | None, mode: str) -> str | None:
    """Resolve the requested execution format without changing the checkpoint config."""
    if mode == "nvfp4":
        raise ValueError(
            "NVFP4 execution is not implemented; the current backend supports fine-grained FP8"
        )
    if method not in {None, "fp8"}:
        raise ValueError(f"checkpoint quantization method {method!r} is not supported")
    if mode == "none":
        return None
    return "fp8" if mode == "fp8" else method


def validate_quantization_device(method: str | None, device: torch.device) -> None:
    if method == "fp8":
        if device.type != "cuda":
            raise ValueError("fine-grained FP8 execution requires a CUDA device")
        capability = torch.cuda.get_device_capability(device)
        if capability < (8, 9):
            raise ValueError(
                f"fine-grained FP8 execution requires compute capability 8.9 or newer; got {capability}"
            )


def prepare_quantization(config, mode: str, device: torch.device) -> str | None:
    checkpoint_method = checkpoint_quantization(config)
    method = resolve_quantization(checkpoint_method, mode)
    validate_quantization_device(method, device)
    if mode == "none" and checkpoint_method == "fp8":
        value = config.quantization_config
        if hasattr(value, "dequantize"):
            value.dequantize = True
        else:
            config.quantization_config = {**value, "dequantize": True}
    return method


def is_fp8_linear(module: torch.nn.Module) -> bool:
    """Identify a block-scaled FP8 Linear by its runtime parameters."""

    weight = getattr(module, "weight", None)
    scales = getattr(module, "weight_scale_inv", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.dtype == torch.float8_e4m3fn
        and isinstance(scales, torch.Tensor)
    )


def apply_linear(module: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Run a normal or fine-grained FP8 Linear without an external kernel fetch."""

    if not is_fp8_linear(module):
        return module(inputs)
    if getattr(module, "activation_scheme", "dynamic") != "dynamic":
        raise ValueError("MangoInfer FP8 Linear currently requires dynamic activation scaling")
    kernel = getattr(module, "_mango_fp8_linear", None)
    if kernel is None:
        from mango.quantization.triton_fp8 import fp8_blockwise_linear

        kernel = fp8_blockwise_linear
    return kernel(
        inputs,
        module.weight,
        module.weight_scale_inv,
        tuple(module.block_size),
        module.bias,
    )


def _fp8_linear_forward(module, inputs: torch.Tensor) -> torch.Tensor:
    return apply_linear(module, inputs)


def patch_fp8_linears(model: torch.nn.Module) -> int:
    """Route Transformers FP8 Linear modules through MangoInfer's local kernel."""

    from mango.quantization.triton_fp8 import fp8_blockwise_linear

    replaced = 0
    for module in model.modules():
        if is_fp8_linear(module):
            module._mango_fp8_linear = fp8_blockwise_linear
            module.forward = MethodType(_fp8_linear_forward, module)
            replaced += 1
    return replaced
