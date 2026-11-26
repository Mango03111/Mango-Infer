"""Collective and point-to-point communication contracts."""

from __future__ import annotations

import torch
import torch.distributed as dist

from mango.distributed.process_group import ParallelState


class Communicator:
    """Backend-neutral communication used by TP, PP and DP components."""

    def __init__(self, state: ParallelState) -> None:
        self.state = state

    @property
    def _available(self) -> bool:
        return self.state.is_distributed and dist.is_available() and dist.is_initialized()

    def all_reduce(self, tensor: torch.Tensor, *, group=None, op=dist.ReduceOp.SUM) -> torch.Tensor:
        if self._available:
            dist.all_reduce(tensor, op=op, group=group or self.state.tensor_group)
        return tensor

    def all_gather(self, tensor: torch.Tensor, *, dim: int = -1, group=None) -> torch.Tensor:
        if not self._available:
            return tensor
        group = group or self.state.tensor_group
        parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, tensor, group=group)
        return torch.cat(parts, dim=dim)

    def reduce_scatter(self, tensor: torch.Tensor, *, group=None) -> torch.Tensor:
        if not self._available:
            return tensor
        group = group or self.state.tensor_group
        world = dist.get_world_size(group)
        chunks = list(tensor.chunk(world, dim=-1))
        output = torch.empty_like(chunks[0])
        dist.reduce_scatter(output, chunks, group=group)
        return output

    def broadcast(self, tensor: torch.Tensor, *, src: int, group=None) -> torch.Tensor:
        if self._available:
            dist.broadcast(tensor, src=src, group=group or self.state.world_group)
        return tensor

    def send(self, tensor: torch.Tensor, *, dst: int, group=None) -> None:
        if self._available:
            dist.send(tensor, dst=dst, group=group or self.state.pipeline_group)

    def recv(self, tensor: torch.Tensor, *, src: int, group=None) -> torch.Tensor:
        if self._available:
            dist.recv(tensor, src=src, group=group or self.state.pipeline_group)
        return tensor

    def barrier(self, *, group=None) -> None:
        if self._available:
            dist.barrier(group=group or self.state.world_group)
