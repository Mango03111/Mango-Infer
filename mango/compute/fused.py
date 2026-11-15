"""CUDA fusion and Decode metadata kernels for optional GPU execution paths."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_rope(
    Q,
    K,
    QW,
    KW,
    COS,
    SIN,
    POS,
    OQ,
    OK,
    QS: tl.constexpr,
    KS: tl.constexpr,
    QH: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    QE: tl.constexpr,
    KE: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, B)
    partner = (d + D // 2) % D
    if head < QH:
        x = tl.load(Q + row * QS + head * D + d, d < D, 0).to(tl.float32)
        w = tl.load(QW + d, d < D, 0).to(tl.float32)
        xp = tl.load(Q + row * QS + head * D + partner, d < D, 0).to(tl.float32)
        wp = tl.load(QW + partner, d < D, 0).to(tl.float32)
        eps = QE
    else:
        x = tl.load(K + row * KS + (head - QH) * D + d, d < D, 0).to(tl.float32)
        w = tl.load(KW + d, d < D, 0).to(tl.float32)
        xp = tl.load(K + row * KS + (head - QH) * D + partner, d < D, 0).to(tl.float32)
        wp = tl.load(KW + partner, d < D, 0).to(tl.float32)
        eps = KE
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    # Preserve the FP16/BF16 rounding boundaries of norm -> two multiplies -> add.
    a = (x * inv * w).to(OQ.dtype.element_ty).to(tl.float32)
    b = (xp * inv * wp).to(OQ.dtype.element_ty).to(tl.float32)
    pos = tl.load(POS + row)
    c = (
        tl.load(COS + pos * (D // 2) + d % (D // 2), d < D, 0)
        .to(OQ.dtype.element_ty)
        .to(tl.float32)
    )
    s = (
        tl.load(SIN + pos * (D // 2) + d % (D // 2), d < D, 0)
        .to(OQ.dtype.element_ty)
        .to(tl.float32)
    )
    ac = (a * c).to(OQ.dtype.element_ty).to(tl.float32)
    bs = (b * s).to(OQ.dtype.element_ty).to(tl.float32)
    value = tl.where(d < D // 2, ac - bs, ac + bs)
    if head < QH:
        tl.store(OQ + (row * QH + head) * D + d, value, d < D)
    else:
        tl.store(OK + (row * KH + head - QH) * D + d, value, d < D)


@torch.library.custom_op("mango::norm_rope", mutates_args=())
def norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    qeps: float,
    keps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    dim = q.shape[-1]
    _norm_rope[(q.shape[0], q.shape[1] + k.shape[1])](
        q,
        k,
        qw,
        kw,
        cos,
        sin,
        positions,
        oq,
        ok,
        q.stride(0),
        k.stride(0),
        q.shape[1],
        k.shape[1],
        dim,
        qeps,
        keps,
        triton.next_power_of_2(dim),
        enable_fp_fusion=False,
    )
    return oq, ok


@norm_rope.register_fake
def _norm_rope_fake(q, k, qw, kw, cos, sin, positions, qeps, keps):
    return torch.empty_like(q), torch.empty_like(k)


@triton.jit
def _add_norm(X, R, W, O, S, D: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    x = tl.load(X + row * D + d, d < D, 0).to(tl.float32)
    r = tl.load(R + row * D + d, d < D, 0).to(tl.float32)
    w = tl.load(W + d, d < D, 0).to(tl.float32)
    total = (x + r).to(S.dtype.element_ty).to(tl.float32)
    inv = tl.rsqrt(tl.sum(total * total, 0) / D + EPS)
    tl.store(S + row * D + d, total, d < D)
    tl.store(O + row * D + d, total * inv * w, d < D)


@torch.library.custom_op("mango::add_norm", mutates_args=())
def add_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    out, summed = torch.empty_like(x), torch.empty_like(x)
    dim = x.shape[-1]
    _add_norm[(x.numel() // dim,)](
        x,
        residual,
        weight,
        out,
        summed,
        dim,
        eps,
        triton.next_power_of_2(dim),
        enable_fp_fusion=False,
    )
    return out, summed


@add_norm.register_fake
def _add_norm_fake(x, residual, weight, eps):
    return torch.empty_like(x), torch.empty_like(x)


@triton.jit
def _advance(
    IDS,
    POS,
    SLOTS,
    LENGTHS,
    TABLES,
    TOKENS,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
):
    rows = tl.arange(0, B)
    p = tl.load(POS + rows, rows < N, 0) + 1
    block = tl.load(TABLES + rows * WIDTH + p // PAGE, rows < N, 0)
    token = tl.load(TOKENS + rows, rows < N, 0)
    tl.store(IDS + rows, token, rows < N)
    tl.store(POS + rows, p, rows < N)
    tl.store(LENGTHS + rows, p + 1, rows < N)
    tl.store(SLOTS + rows, block * PAGE + p % PAGE, rows < N)


def advance_decode(tensors, tokens, block_size):
    ids, positions, slots, tables, lengths, _ = tensors
    n = ids.numel()
    _advance[(1,)](
        ids,
        positions,
        slots,
        lengths,
        tables,
        tokens,
        tables.shape[1],
        block_size,
        n,
        triton.next_power_of_2(n),
    )
