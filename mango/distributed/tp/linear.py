"""Inference tensor-parallel linear layers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mango.distributed.communication import Communicator
from mango.distributed.process_group import ParallelState


class ColumnParallelLinear(nn.Module):
    """Shard output features and gather the result for the next full layer."""

    def __init__(self, source: nn.Linear, state: ParallelState, *, gather_output: bool = True):
        super().__init__()
        if source.out_features % state.tp_size:
            raise ValueError("out_features must be divisible by tensor_parallel_size")
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.gather_output = gather_output
        self.tensor_parallel_size = state.tp_size
        self.tensor_rank = state.tensor_rank
        out_per_rank = source.out_features // state.tp_size
        weight = source.weight.detach().chunk(state.tp_size, dim=0)[state.tensor_rank].contiguous()
        self.weight = nn.Parameter(weight, requires_grad=False)
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            bias = source.bias.detach().chunk(state.tp_size, dim=0)[state.tensor_rank].contiguous()
            self.bias = nn.Parameter(bias, requires_grad=False)
        self._communicator = Communicator(state)
        self._output_features_per_rank = out_per_rank

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = F.linear(input, self.weight, self.bias)
        if self.gather_output and self.tensor_parallel_size > 1:
            output = self._communicator.all_gather(output, dim=-1)
        return output


class RowParallelLinear(nn.Module):
    """Shard input features and reduce partial output across tensor ranks."""

    def __init__(self, source: nn.Linear, state: ParallelState, *, input_is_parallel: bool = False):
        super().__init__()
        if source.in_features % state.tp_size:
            raise ValueError("in_features must be divisible by tensor_parallel_size")
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.input_is_parallel = input_is_parallel
        self.tensor_parallel_size = state.tp_size
        self.tensor_rank = state.tensor_rank
        in_per_rank = source.in_features // state.tp_size
        weight = source.weight.detach().chunk(state.tp_size, dim=1)[state.tensor_rank].contiguous()
        self.weight = nn.Parameter(weight, requires_grad=False)
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(source.bias.detach().clone(), requires_grad=False)
        self._communicator = Communicator(state)
        self._input_features_per_rank = in_per_rank

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.tensor_parallel_size > 1 and not self.input_is_parallel:
            input = input.chunk(self.tensor_parallel_size, dim=-1)[self.tensor_rank].contiguous()
        output = F.linear(input, self.weight, None)
        if self.tensor_parallel_size > 1:
            output = self._communicator.all_reduce(output)
        if self.bias is not None:
            output = output + self.bias
        return output
