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
    packed_rows = token_rows.index_select(0, order)
    packed = hidden_states.index_select(0, packed_rows)
    plan = DispatchPlan(
        token_rows=packed_rows,
        expert_ids=flat_experts.index_select(0, order),
        weights=flat_weights.index_select(0, order),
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

    output = torch.zeros(
        plan.num_tokens,
        expert_outputs.shape[-1],
        dtype=torch.float32,
        device=expert_outputs.device,
    )
    output.index_add_(
        0,
        plan.token_rows,
        expert_outputs.float() * plan.weights.float().unsqueeze(-1),
    )
    return output.to(expert_outputs.dtype)
