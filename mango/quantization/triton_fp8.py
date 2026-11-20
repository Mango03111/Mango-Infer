"""Local Triton kernels for dynamic-activation, block-scaled FP8 Linear."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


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


def fp8_blockwise_linear(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int],
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a `[128, 128]` block-scaled FP8 weight matrix to dynamic FP8 inputs."""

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

    original_shape = inputs.shape[:-1]
    x = inputs.reshape(-1, in_features).contiguous()
    rows = x.shape[0]
    qx = torch.empty((rows, in_features), dtype=torch.float8_e4m3fn, device=x.device)
    x_scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    y = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    _quantize_rows[(rows,)](x, qx, x_scale, in_features, triton.next_power_of_2(in_features))
    grid = (triton.cdiv(rows, 16), triton.cdiv(out_features, 64))
    bias_arg = bias if bias is not None else torch.empty((0,), device=x.device, dtype=x.dtype)
    _blockwise_fp8_mm[grid](
        qx,
        weight,
        x_scale,
        weight_scale_inv,
        bias_arg,
        y,
        rows,
        out_features,
        in_features,
        expected_scale_shape[1],
        bias is not None,
        16,
        64,
        128,
        num_warps=4,
    )
    return y.reshape(*original_shape, out_features)
