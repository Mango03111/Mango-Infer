"""Pipeline stage metadata and boundary communication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mango.distributed.communication import Communicator
from mango.distributed.pp.partition import local_layer_range
from mango.distributed.process_group import ParallelState


@dataclass(frozen=True, slots=True)
class PipelineStage:
    state: ParallelState
    first_layer: int
    last_layer: int

    @classmethod
    def for_model(cls, state: ParallelState, num_layers: int) -> PipelineStage:
        first, last = local_layer_range(num_layers, state.topology)
        return cls(state, first, last)

    @property
    def is_first(self) -> bool:
        return self.state.pipeline_rank == 0

    @property
    def is_last(self) -> bool:
        return self.state.pipeline_rank == self.state.pp_size - 1

    def send_forward(self, hidden_states: torch.Tensor) -> None:
        if not self.is_last:
            Communicator(self.state).send(
                hidden_states,
                dst=self.state.rank + self.state.tp_size,
                group=self.state.pipeline_group,
            )

    def recv_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.is_first:
            return Communicator(self.state).recv(
                hidden_states,
                src=self.state.rank - self.state.tp_size,
                group=self.state.pipeline_group,
            )
        return hidden_states
