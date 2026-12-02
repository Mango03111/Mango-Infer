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


def apply_linear(
    module: torch.nn.Module, inputs: torch.Tensor, *, optimized: bool = False,
) -> torch.Tensor:
    """Run a normal or fine-grained FP8 Linear without an external kernel fetch."""

    if not is_fp8_linear(module):
        return module(inputs)
    if getattr(module, "activation_scheme", "dynamic") != "dynamic":
        raise ValueError("MangoInfer FP8 Linear currently requires dynamic activation scaling")
    if optimized:
        from mango.quantization.triton_fp8 import fp8_blockwise_linear

        return fp8_blockwise_linear(
            inputs, module.weight, module.weight_scale_inv, tuple(module.block_size),
            module.bias, optimized=True,
        )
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


class MergedFP8Projections(torch.nn.Module):
    """Merge projections that share an input and align on FP8 weight blocks."""

    @torch.no_grad()
    def __init__(self, *projections: torch.nn.Module) -> None:
        super().__init__()
        self.block_size = (128, 128)
        block_n, block_k = self.block_size
        in_features = projections[0].weight.shape[-1]
        self.output_sizes = tuple(projection.weight.shape[0] for projection in projections)
        scale_rows = tuple(size // block_n for size in self.output_sizes)
        for projection, size, rows in zip(projections, self.output_sizes, scale_rows, strict=True):
            if tuple(projection.block_size) != self.block_size:
                raise ValueError("Merged FP8 projections require 128x128 weight blocks")
            if getattr(projection, "activation_scheme", "dynamic") != "dynamic":
                raise ValueError("Merged FP8 projections require dynamic activation scaling")
            if (
                projection.weight.shape != (size, in_features)
                or size % block_n
                or in_features % block_k
            ):
                raise ValueError("Merged FP8 projections require block-aligned weights with equal input width")
            scales = projection.weight_scale_inv
            if scales.shape != (rows, in_features // block_k) or scales.dtype != torch.float32:
                raise ValueError("Merged FP8 projections require matching FP32 block scales")
            if projection.bias is not None and projection.bias.shape != (size,):
                raise ValueError("FP8 Q/K/V projection bias must match its output width")

        # Concatenate the encoded bytes so no weights are dequantized or rounded.
        weight = torch.cat([p.weight.contiguous().view(torch.uint8) for p in projections], dim=0)
        self.register_buffer("weight", weight.view(torch.float8_e4m3fn), persistent=False)
        self.register_buffer(
            "weight_scale_inv",
            torch.cat([p.weight_scale_inv for p in projections], dim=0),
            persistent=False,
        )
        bias_reference = next((p.bias for p in projections if p.bias is not None), None)
        bias = None
        if bias_reference is not None:
            bias = torch.cat([
                p.bias if p.bias is not None else bias_reference.new_zeros(size)
                for p, size in zip(projections, self.output_sizes, strict=True)
            ])
        self.register_buffer("bias", bias, persistent=False)

        # Keep the checkpoint modules usable by the reference forward while
        # sharing weight and scale storage with the native projection on the loaded device.
        for projection, weight_slice, scale_slice in zip(
            projections,
            self.weight.split(self.output_sizes, dim=0),
            self.weight_scale_inv.split(scale_rows, dim=0),
            strict=True,
        ):
            projection.weight.set_(weight_slice)
            projection.weight_scale_inv.set_(scale_slice)

    def forward(self, inputs: torch.Tensor, *, optimized: bool = False) -> tuple[torch.Tensor, ...]:
        return apply_linear(self, inputs, optimized=optimized).split(self.output_sizes, dim=-1)

    def after_add_norm(self, inputs: torch.Tensor, residual: torch.Tensor, norm: torch.nn.Module):
        from mango.quantization.triton_fp8 import fp8_linear_after_add_norm

        output, summed = fp8_linear_after_add_norm(
            inputs, residual, norm.weight, norm.variance_epsilon,
            self.weight, self.weight_scale_inv, self.block_size, self.bias,
        )
        return output.split(self.output_sizes, dim=-1), summed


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
