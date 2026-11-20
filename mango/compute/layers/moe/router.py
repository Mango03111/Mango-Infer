"""Model-independent sparse MoE routing primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class RoutingResult:
    """Top-k expert ids and their normalized routing weights."""

    weights: torch.Tensor
    expert_ids: torch.Tensor


class TopKRouter(nn.Module):
    """A linear router with deterministic softmax top-k selection."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        *,
        renormalize: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_experts <= 0:
            raise ValueError("hidden_size and num_experts must be positive")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.top_k = top_k
        self.renormalize = renormalize

    def forward(self, hidden_states: torch.Tensor) -> RoutingResult:
        if hidden_states.ndim != 2:
            raise ValueError("router input must have shape [tokens, hidden_size]")
        return route_experts(
            self.gate(hidden_states),
            self.top_k,
            renormalize=self.renormalize,
        )


def route_experts(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool = True,
) -> RoutingResult:
    """Select experts from router logits without changing the input tensor."""

    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape [tokens, num_experts]")
    num_experts = router_logits.shape[-1]
    if not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be in [1, num_experts]")

    scores = torch.softmax(router_logits.float(), dim=-1)
    weights, expert_ids = torch.topk(scores, top_k, dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).eps)
    return RoutingResult(weights=weights, expert_ids=expert_ids)


def expert_load(expert_ids: torch.Tensor, num_experts: int | None = None) -> torch.Tensor:
    """Count token assignments per expert for observability and benchmarks."""

    if expert_ids.ndim != 2:
        raise ValueError("expert_ids must have shape [tokens, top_k]")
    count = int(expert_ids.max().item()) + 1 if expert_ids.numel() else 0
    size = max(count, int(num_experts or 0))
    return torch.bincount(expert_ids.reshape(-1).long(), minlength=size)
