"""Attention backend selection with a portable PyTorch fallback."""

from __future__ import annotations

from enum import StrEnum

import torch
import torch.nn.functional as functional


class AttentionBackend(StrEnum):
    AUTO = "auto"
    SDPA = "sdpa"
    FLASH = "flash"


def flash_attention_available() -> bool:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def select_attention_backend(
    requested: AttentionBackend | str = AttentionBackend.AUTO,
    *,
    device: torch.device | str | None = None,
) -> AttentionBackend:
    backend = AttentionBackend(requested)
    resolved_device = torch.device(device) if device is not None else torch.device("cpu")
    if backend == AttentionBackend.AUTO:
        return AttentionBackend.FLASH if resolved_device.type == "cuda" and flash_attention_available() else AttentionBackend.SDPA
    if backend == AttentionBackend.FLASH and not flash_attention_available():
        raise RuntimeError("FlashAttention backend requested but it is unavailable")
    return backend


def attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool = False,
    backend: AttentionBackend | str = AttentionBackend.AUTO,
) -> torch.Tensor:
    """Compute attention for tensors shaped ``[batch, heads, tokens, dim]``."""

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key, and value must have four dimensions")
    if key.shape != value.shape:
        raise ValueError("key and value must have identical shapes")
    if query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key batch/head dimensions are incompatible")
    selected = select_attention_backend(backend, device=query.device)
    if selected == AttentionBackend.FLASH:
        from flash_attn import flash_attn_func

        output = flash_attn_func(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            causal=causal,
        )
        return output.transpose(1, 2)
    if query.shape[1] != key.shape[1]:
        if query.shape[1] % key.shape[1] != 0:
            raise ValueError("query heads must be divisible by key/value heads")
        groups = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    return functional.scaled_dot_product_attention(query, key, value, is_causal=causal)
