"""Readable local expert implementations used as the MoE correctness path."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLUExperts(nn.Module):
    """Batched expert weights with a simple per-expert fallback implementation.

    The weight layout follows Qwen3-MoE and vLLM's fused layout:
    ``gate_up_weight=[num_experts, 2 * intermediate, hidden]`` and
    ``down_weight=[num_experts, hidden, intermediate]``.
    """

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        if min(num_experts, hidden_size, intermediate_size) <= 0:
            raise ValueError("expert dimensions must be positive")
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_up_weight = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        )
        self.down_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.gate_up_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.down_weight, mean=0.0, std=0.02)

    def load_fused(self, gate_up_weight: torch.Tensor, down_weight: torch.Tensor) -> None:
        if gate_up_weight.shape != self.gate_up_weight.shape:
            raise ValueError(
                f"gate_up_weight shape {tuple(gate_up_weight.shape)} != "
                f"{tuple(self.gate_up_weight.shape)}"
            )
        if down_weight.shape != self.down_weight.shape:
            raise ValueError(
                f"down_weight shape {tuple(down_weight.shape)} != "
                f"{tuple(self.down_weight.shape)}"
            )
        with torch.no_grad():
            self.gate_up_weight.copy_(gate_up_weight)
            self.down_weight.copy_(down_weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        if hidden_states.ndim != 2 or expert_ids.ndim != 1:
            raise ValueError("expert inputs must have shapes [rows, hidden] and [rows]")
        if hidden_states.shape[0] != expert_ids.numel():
            raise ValueError("expert ids must match the number of input rows")
        if expert_ids.numel() == 0:
            return torch.empty_like(hidden_states)
        return apply_swiglu_experts(
            hidden_states,
            expert_ids,
            self.gate_up_weight,
            self.down_weight,
            self.num_experts,
        )


class SharedSwiGLU(nn.Module):
    """Optional shared expert branch used by older Qwen MoE variants."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.output_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(hidden_states).chunk(2, dim=-1)
        output = self.down(F.silu(gate) * up)
        return torch.sigmoid(self.output_gate(hidden_states)) * output


def apply_swiglu_experts(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    num_experts: int | None = None,
) -> torch.Tensor:
    """Apply fused Qwen expert weights without copying them into a module.

    The native model adapter uses this function with parameters owned by the
    loaded Transformers model. Keeping the operation functional avoids a
    second copy of the expert weights for every decoder layer.
    """

    if hidden_states.ndim != 2 or expert_ids.ndim != 1:
        raise ValueError("expert inputs must have shapes [rows, hidden] and [rows]")
    if hidden_states.shape[0] != expert_ids.numel():
        raise ValueError("expert ids must match the number of input rows")
    if gate_up_weight.ndim != 3 or down_weight.ndim != 3:
        raise ValueError("expert weights must be rank-3 tensors")
    expert_count = gate_up_weight.shape[0] if num_experts is None else num_experts
    if gate_up_weight.shape[0] != expert_count or down_weight.shape[0] != expert_count:
        raise ValueError("expert weight count does not match num_experts")
    if expert_ids.numel() == 0:
        return torch.empty_like(hidden_states)
    if int(expert_ids.min()) < 0 or int(expert_ids.max()) >= expert_count:
        raise ValueError("expert id is outside the local expert range")

    output = torch.zeros_like(hidden_states)
    for expert_id in torch.unique(expert_ids, sorted=True).tolist():
        rows = torch.where(expert_ids == expert_id)[0]
        selected = hidden_states.index_select(0, rows)
        gate_up = F.linear(selected, gate_up_weight[expert_id])
        gate, up = gate_up.chunk(2, dim=-1)
        activated = F.silu(gate) * up
        expert_output = F.linear(activated, down_weight[expert_id])
        output.index_copy_(0, rows, expert_output)
    return output


@torch.library.custom_op("mango::local_swiglu_experts", mutates_args=())
def local_swiglu_experts(
    hidden_states: torch.Tensor,
    expert_ids: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Keep eager, data-dependent execution opaque within compiled inference."""
    return apply_swiglu_experts(hidden_states, expert_ids, gate_up_weight, down_weight, num_experts)


@local_swiglu_experts.register_fake
def _local_swiglu_experts_fake(hidden_states, expert_ids, gate_up_weight, down_weight, num_experts):
    # Expert selection is data-dependent, but the output shape is fixed.
    return torch.empty_like(hidden_states)
