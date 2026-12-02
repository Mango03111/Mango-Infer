"""Local Triton kernels for dynamic-activation, block-scaled FP8 Linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.runtime.driver import driver


# These are the SM89 shapes for which BN=32 beat the default BN=64.
_SMALL_TILE_SHAPES = frozenset({
    (1, 4096, 1024), (4, 4096, 1024),
    (1, 1024, 2048), (4, 1024, 2048), (8, 1024, 2048),
    (1, 1024, 3072), (4, 1024, 3072), (8, 1024, 3072),
})

# CompiledKernel's launcher calling convention is verified for this version.
_REUSE_COMPILED_KERNELS = triton.__version__ == "3.7.1"


@dataclass(slots=True)
class _Launchers:
    quantize: Callable[..., None] | None = None
    matmul: Callable[..., None] | None = None


@lru_cache(maxsize=64)
def _decode_launchers(
    device: int, rows: int, out_features: int, in_features: int,
    dtype: torch.dtype, tile_n: int,
) -> _Launchers:
    return _Launchers()


@triton.jit
def _quantize_rows(X, Q, S, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    values = tl.load(X + row * K + k, k < K, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0) / 448.0, 1.0e-12)
    quantized = (values / scale).to(tl.float8e4nv)
    tl.store(Q + row * K + k, quantized, k < K)
    tl.store(S + row, scale)


@triton.jit
def _blockwise_fp8_mm(
    X,
    W,
    X_SCALE,
    W_SCALE_INV,
    BIAS,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SCALE_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    k_offsets = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block_k in range(K // BK):
        ks = block_k * BK + k_offsets
        a = tl.load(X + rows[:, None] * K + ks[None, :], rows[:, None] < M, other=0.0)
        b = tl.load(W + cols[None, :] * K + ks[:, None], cols[None, :] < N, other=0.0)
        partial = tl.dot(a, b)
        input_scale = tl.load(X_SCALE + rows, rows < M, other=0)
        weight_scale = tl.load(
            W_SCALE_INV + (cols // 128) * SCALE_K + block_k,
            cols < N,
            other=0,
        )
        acc += partial * input_scale[:, None] * weight_scale[None, :]
    if HAS_BIAS:
        acc += tl.load(BIAS + cols, cols < N, other=0)[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _add_norm_quantize_rows(
    X, RESIDUAL, WEIGHT, QUANTIZED, SCALE, SUM,
    WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + cols, cols < WIDTH, other=0).to(tl.float32)
    residual = tl.load(RESIDUAL + row * WIDTH + cols, cols < WIDTH, other=0).to(tl.float32)
    weight = tl.load(WEIGHT + cols, cols < WIDTH, other=0).to(tl.float32)
    summed = (x + residual).to(SUM.dtype.element_ty).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(summed * summed, 0) / WIDTH + EPS)
    # Keep the intermediate roundings of the separate Triton Add + RMSNorm.
    normalized = (summed * inv_rms * weight).to(SUM.dtype.element_ty).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(normalized), 0) / 448.0, 1.0e-12)
    tl.store(SUM + row * WIDTH + cols, summed, cols < WIDTH)
    tl.store(QUANTIZED + row * WIDTH + cols, (normalized / scale).to(tl.float8e4nv), cols < WIDTH)
    tl.store(SCALE + row, scale)


def _validate_linear(inputs, weight, weight_scale_inv, block_size):
    if inputs.device.type != "cuda":
        raise ValueError("fine-grained FP8 Linear requires CUDA")
    if block_size != (128, 128):
        raise ValueError(f"unsupported FP8 weight block size: {block_size}")
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("FP8 weight must be a rank-2 float8_e4m3fn tensor")
    out_features, in_features = weight.shape
    if in_features % 128 or out_features % 128:
        raise ValueError("FP8 Linear dimensions must be divisible by 128")
    expected_scale_shape = (out_features // 128, in_features // 128)
    if tuple(weight_scale_inv.shape) != expected_scale_shape:
        raise ValueError(
            f"weight scale shape {tuple(weight_scale_inv.shape)} does not match "
            f"expected {expected_scale_shape}"
        )
    if weight_scale_inv.dtype != torch.float32:
        raise ValueError("FP8 weight scales must use float32")
    if inputs.shape[-1] != in_features:
        raise ValueError("FP8 Linear input feature size does not match weight")

    return expected_scale_shape[1]


def _can_reuse_launchers(x, weight, weight_scale_inv, quantized, scale, output, bias) -> bool:
    if (
        not _REUSE_COMPILED_KERNELS
        or torch.compiler.is_compiling()
        or not 0 < x.shape[0] <= 16
        or bias is not None
        or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.device != x.device
        or weight_scale_inv.device != x.device
    ):
        return False

    knobs = triton.knobs
    if (
        knobs.runtime.debug
        or knobs.compilation.instrumentation_mode
        or knobs.runtime.add_stages_inspection_hook is not None
        or any(bool(getattr(hook, "calls", hook)) for hook in (
            knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook,
        ))
        or _quantize_rows.pre_run_hooks
        or _blockwise_fp8_mm.pre_run_hooks
    ):
        return False

    # Match the pointer alignment specialization and use the caller's current stream.
    addresses = (
        x.data_ptr() | weight.data_ptr() | weight_scale_inv.data_ptr()
        | quantized.data_ptr() | scale.data_ptr() | output.data_ptr()
    )
    return (
        addresses % 16 == 0
        and driver.active.get_current_device() == x.device.index
        and not torch.cuda.is_current_stream_capturing()
    )


def _run_linear(
    x, quantized, scale, weight, weight_scale_inv, scale_k, bias, *,
    quantize: bool, optimized: bool,
):
    rows, in_features = x.shape
    out_features = weight.shape[0]
    tile_n = 64
    if optimized and not torch.compiler.is_compiling():
        if (rows, out_features, in_features) in _SMALL_TILE_SHAPES:
            tile_n = 32
    output = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    bias_arg = bias if bias is not None else torch.empty((0,), device=x.device, dtype=x.dtype)

    cache = None
    stream = None
    if optimized and _can_reuse_launchers(x, weight, weight_scale_inv, quantized, scale, output, bias):
        cache = _decode_launchers(x.device.index, rows, out_features, in_features, x.dtype, tile_n)
        if cache.quantize is not None or cache.matmul is not None:
            stream = driver.active.get_current_stream(x.device.index)

    if quantize:
        grid = (rows, 1, 1)
        args = (x, quantized, scale, in_features, triton.next_power_of_2(in_features))
        if cache is not None and cache.quantize is not None:
            cache.quantize(*args, stream=stream)
        else:
            kernel = _quantize_rows[grid](*args)
            if cache is not None and kernel is not None:
                cache.quantize = kernel[grid]

    grid = (triton.cdiv(rows, 16), triton.cdiv(out_features, tile_n), 1)
    args = (
        quantized, weight, scale, weight_scale_inv, bias_arg, output,
        rows, out_features, in_features, scale_k, bias is not None, 16, tile_n, 128,
    )
    if cache is not None and cache.matmul is not None:
        cache.matmul(*args, stream=stream)
    else:
        kernel = _blockwise_fp8_mm[grid](*args, num_warps=4)
        if cache is not None and kernel is not None:
            cache.matmul = kernel[grid]
    return output


def fp8_blockwise_linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int],
    bias: torch.Tensor | None = None,
    *,
    optimized: bool = False,
) -> torch.Tensor:
    """Apply a [128, 128] block-scaled FP8 weight matrix to dynamic FP8 inputs."""
    scale_k = _validate_linear(inputs, weight, weight_scale_inv, block_size)
    x = inputs.reshape(-1, weight.shape[1]).contiguous()
    rows = x.shape[0]
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    output = _run_linear(
        x, quantized, scale, weight, weight_scale_inv, scale_k, bias,
        quantize=True, optimized=optimized,
    )
    return output.reshape(*inputs.shape[:-1], weight.shape[0])


def fp8_linear_after_add_norm(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    epsilon: float,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int],
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse residual addition, RMSNorm and FP8 row quantization before a Linear."""
    scale_k = _validate_linear(inputs, weight, weight_scale_inv, block_size)
    x = inputs.contiguous()
    rows, width = x.shape
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    summed = torch.empty_like(x)
    _add_norm_quantize_rows[(rows,)](
        x, residual.contiguous(), norm_weight.contiguous(), quantized, scale, summed,
        width, epsilon, triton.next_power_of_2(width), enable_fp_fusion=False,
    )
    output = _run_linear(
        summed, quantized, scale, weight, weight_scale_inv, scale_k, bias,
        quantize=False, optimized=True,
    )
    return output, summed
