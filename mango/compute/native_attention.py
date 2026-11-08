"""Explicit paged attention used by the native Qwen3 execution path."""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.library.custom_op("mango::paged_attention", mutates_args=("key_cache", "value_cache"))
def paged_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
    tables: torch.Tensor,
    lengths: torch.Tensor,
    cu_query: torch.Tensor,
    prefill: bool,
    max_query: int,
    max_key: int,
    backend: str,
    layer_id: int,
) -> torch.Tensor:
    # Declare mutation on the entire pool: passing per-layer views through
    # compilation can hide externally observable writes during functionalization.
    key_cache = key_cache[layer_id]
    value_cache = value_cache[layer_id]
    heads, dim = key.shape[-2:]
    key_cache.view(-1, heads, dim).index_copy_(0, slots.long(), key)
    value_cache.view(-1, heads, dim).index_copy_(0, slots.long(), value)
    if backend == "flash":
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

        if prefill:
            cu_key = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int32, device=query.device),
                    lengths.cumsum(0, dtype=torch.int32),
                )
            )
            result = flash_attn_varlen_func(
                query.contiguous(),
                key_cache,
                value_cache,
                cu_query,
                cu_key,
                max_query,
                max_key,
                causal=True,
                block_table=tables,
            )
        else:
            result = flash_attn_with_kvcache(
                query[:, None].contiguous(),
                key_cache,
                value_cache,
                cache_seqlens=lengths,
                block_table=tables,
                causal=True,
            )[:, 0]
        return result.contiguous()
    # Correctness backend: gather logical pages and use an explicit bottom-right
    # causal mask, including prefix offsets and single-token decode.
    output = torch.empty_like(query)
    offsets = cu_query.tolist()
    for row, length in enumerate(lengths.tolist()):
        begin, end = offsets[row : row + 2]
        count = end - begin
        page_size = key_cache.shape[1]
        pages = tables[row, : (length + page_size - 1) // page_size].long()
        keys = key_cache[pages].flatten(0, 1)[:length]
        values = value_cache[pages].flatten(0, 1)[:length]
        groups = query.shape[1] // heads
        keys = keys.repeat_interleave(groups, dim=1).transpose(0, 1)[None]
        values = values.repeat_interleave(groups, dim=1).transpose(0, 1)[None]
        mask = torch.arange(length, device=query.device)[None, :] <= (
            torch.arange(count, device=query.device)[:, None] + length - count
        )
        result = F.scaled_dot_product_attention(
            query[begin:end].transpose(0, 1)[None], keys, values, attn_mask=mask
        )
        output[begin:end] = result[0].transpose(0, 1)
    return output


@paged_attention.register_fake
def _paged_attention_fake(
    query,
    key,
    value,
    key_cache,
    value_cache,
    slots,
    tables,
    lengths,
    cu_query,
    prefill,
    max_query,
    max_key,
    backend,
    layer_id,
):
    return torch.empty_like(query)


@torch.library.custom_op("mango::fast_norm", mutates_args=())
def fast_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    from flashinfer.norm import rmsnorm

    return rmsnorm(x.reshape(-1, x.shape[-1]).contiguous(), weight, eps, enable_pdl=False).reshape(
        x.shape
    )


@fast_norm.register_fake
def _fast_norm_fake(x, weight, eps):
    return torch.empty_like(x)


@torch.library.custom_op("mango::fast_activation", mutates_args=())
def fast_activation(x: torch.Tensor) -> torch.Tensor:
    from flashinfer.activation import silu_and_mul

    return silu_and_mul(x.contiguous())


@fast_activation.register_fake
def _fast_activation_fake(x):
    return torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype)
