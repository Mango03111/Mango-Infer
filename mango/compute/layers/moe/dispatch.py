"""Token permutation and weighted result combination for local MoE execution."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class DispatchPlan:
    """Metadata needed to combine packed expert results back to token order."""

    token_rows: torch.Tensor
    expert_ids: torch.Tensor
    weights: torch.Tensor
    restore_order: torch.Tensor
    num_tokens: int
    top_k: int


def dispatch_tokens(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, DispatchPlan]:
    """Pack token copies by expert id for local expert computation."""

    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must have shape [tokens, hidden_size]")
    if expert_ids.ndim != 2 or weights.shape != expert_ids.shape:
        raise ValueError("expert_ids and weights must have shape [tokens, top_k]")
    if expert_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError("routing tensors must have the same token count")

    tokens, top_k = expert_ids.shape
    flat_experts = expert_ids.reshape(-1).to(torch.long)
    flat_weights = weights.reshape(-1)
    token_rows = torch.arange(tokens, device=hidden_states.device).repeat_interleave(top_k)
    order = torch.argsort(flat_experts, stable=True)
    packed_positions = torch.arange(order.numel(), device=order.device)
    restore_order = torch.empty_like(order).scatter_(0, order, packed_positions)
    packed_rows = token_rows.index_select(0, order)
    packed = hidden_states.index_select(0, packed_rows)
    plan = DispatchPlan(
        token_rows=packed_rows,
        expert_ids=flat_experts.index_select(0, order),
        weights=flat_weights.index_select(0, order),
        restore_order=restore_order,
        num_tokens=tokens,
        top_k=top_k,
    )
    return packed, plan


def combine_tokens(expert_outputs: torch.Tensor, plan: DispatchPlan) -> torch.Tensor:
    """Apply routing weights and restore the original token order."""

    if expert_outputs.ndim != 2:
        raise ValueError("expert_outputs must have shape [tokens * top_k, hidden_size]")
    if expert_outputs.shape[0] != plan.token_rows.numel():
        raise ValueError("expert output count does not match dispatch plan")

    combine = _compiled_combine if torch.compiler.is_compiling() else _weighted_sum
    return combine(expert_outputs, plan.weights, plan.restore_order, plan.top_k)


def _weighted_sum(expert_outputs, weights, restore_order, top_k):
    weighted = expert_outputs.float() * weights.float().unsqueeze(-1)
    # Restore each token's original top-k order before reducing. CUDA index_add
    # can accumulate the same token's expert contributions in varying order.
    output = weighted.index_select(0, restore_order).reshape(
        expert_outputs.shape[0] // top_k, top_k, expert_outputs.shape[-1]
    ).sum(dim=1)
    return output.to(expert_outputs.dtype)


@torch.library.custom_op("mango::moe_combine", mutates_args=())
def _compiled_combine(
    outputs: torch.Tensor, weights: torch.Tensor, restore_order: torch.Tensor, top_k: int,
) -> torch.Tensor:
    # Use the same FP32 reduction as the eager path before rounding to BF16.
    return _weighted_sum(outputs, weights, restore_order, top_k)


@_compiled_combine.register_fake
def _compiled_combine_fake(outputs, weights, restore_order, top_k):
    return outputs.new_empty((outputs.shape[0] // top_k, outputs.shape[1]))
