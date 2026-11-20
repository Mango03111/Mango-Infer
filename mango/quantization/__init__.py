"""Quantization configuration and execution helpers."""

from mango.quantization.fp8 import (
    apply_linear,
    is_fp8_linear,
    patch_fp8_linears,
    prepare_quantization,
)

__all__ = ["apply_linear", "is_fp8_linear", "patch_fp8_linears", "prepare_quantization"]
