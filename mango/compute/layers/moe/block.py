"""Sparse MoE block combining routing, local experts and optional shared experts."""

from __future__ import annotations

import torch
from torch import nn

from mango.compute.layers.moe.dispatch import combine_tokens, dispatch_tokens
from mango.compute.layers.moe.experts import SharedSwiGLU, SwiGLUExperts
from mango.compute.layers.moe.router import RoutingResult, TopKRouter


class SparseMoEBlock(nn.Module):
    """A correct local sparse MoE block with an explicit execution boundary."""

    def __init__(self, config, *, expert_compute: nn.Module | None = None) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        num_experts = int(config.num_experts)
        top_k = int(config.num_experts_per_tok)
        intermediate_size = int(config.moe_intermediate_size)
        self.router = TopKRouter(
            hidden_size,
            num_experts,
            top_k,
            renormalize=bool(getattr(config, "norm_topk_prob", True)),
        )
        self.experts = expert_compute or SwiGLUExperts(
            num_experts,
            hidden_size,
            intermediate_size,
        )
        shared_size = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
        self.shared_expert = SharedSwiGLU(hidden_size, shared_size) if shared_size else None

    def route(self, hidden_states: torch.Tensor) -> RoutingResult:
        return self.router(hidden_states)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_shape = hidden_states.shape
        if hidden_states.ndim < 2:
            raise ValueError("hidden_states must have at least two dimensions")
        hidden = hidden_states.reshape(-1, original_shape[-1])
        routing = self.route(hidden)
        packed, plan = dispatch_tokens(hidden, routing.expert_ids, routing.weights)
        expert_output = self.experts(packed, plan.expert_ids)
        output = combine_tokens(expert_output, plan)
        if self.shared_expert is not None:
            output = output + self.shared_expert(hidden)
        return output.reshape(original_shape)
