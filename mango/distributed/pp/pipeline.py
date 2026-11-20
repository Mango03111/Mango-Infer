"""Pipeline execution helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mango.distributed.communication import Communicator
from mango.distributed.process_group import ParallelState


@dataclass(frozen=True, slots=True)
class PipelineTensor:
    """Hidden state plus its originating microbatch identifier."""

    microbatch_id: int
    hidden_states: torch.Tensor


class PipelineCommunicator:
    """Point-to-point hidden-state exchange between adjacent stages."""

    def __init__(self, state: ParallelState) -> None:
        self.state = state
        self._comm = Communicator(state)

    def send(self, payload: PipelineTensor) -> None:
        if self.state.pipeline_rank == self.state.pp_size - 1:
            return
        self._comm.send(
            payload.hidden_states,
            dst=self.state.rank + self.state.tp_size,
            group=self.state.pipeline_group,
        )

    def recv(self, hidden_states: torch.Tensor, *, microbatch_id: int) -> PipelineTensor:
        if self.state.pipeline_rank == 0:
            return PipelineTensor(microbatch_id, hidden_states)
        self.recv_forward(hidden_states)
        return PipelineTensor(microbatch_id, hidden_states)

    def send_forward(self, hidden_states: torch.Tensor) -> None:
        if self.state.pipeline_rank < self.state.pp_size - 1:
            self._comm.send(
                hidden_states,
                dst=self.state.rank + self.state.tp_size,
                group=self.state.pipeline_group,
            )

    def recv_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.state.pipeline_rank > 0:
            self._comm.recv(
                hidden_states,
                src=self.state.rank - self.state.tp_size,
                group=self.state.pipeline_group,
            )
        return hidden_states

    def send_backward(self, hidden_states: torch.Tensor) -> None:
        if self.state.pipeline_rank > 0:
            self._comm.send(
                hidden_states,
                dst=self.state.rank - self.state.tp_size,
                group=self.state.pipeline_group,
            )

    def recv_backward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.state.pipeline_rank < self.state.pp_size - 1:
            self._comm.recv(
                hidden_states,
                src=self.state.rank + self.state.tp_size,
                group=self.state.pipeline_group,
            )
        return hidden_states
