"""Tensor-parallel tensor mappings."""

from __future__ import annotations

import torch

from mango.distributed.communication import Communicator
from mango.distributed.process_group import ParallelState


def split_tensor(tensor: torch.Tensor, state: ParallelState, *, dim: int = -1) -> torch.Tensor:
    if state.tp_size == 1:
        return tensor
    if tensor.shape[dim] % state.tp_size:
        raise ValueError("tensor dimension must be divisible by tensor_parallel_size")
    return tensor.chunk(state.tp_size, dim=dim)[state.tensor_rank].contiguous()


def gather_tensor(tensor: torch.Tensor, state: ParallelState, *, dim: int = -1) -> torch.Tensor:
    if state.tp_size == 1:
        return tensor
    return Communicator(state).all_gather(tensor, dim=dim)


def reduce_tensor(tensor: torch.Tensor, state: ParallelState) -> torch.Tensor:
    return Communicator(state).all_reduce(tensor)
