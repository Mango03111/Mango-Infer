"""Data-parallel replica metadata."""

from __future__ import annotations

from dataclasses import dataclass

from mango.distributed.process_group import ParallelState


@dataclass(frozen=True, slots=True)
class Replica:
    data_rank: int
    pipeline_rank: int
    tensor_rank: int
    active_requests: int = 0


class ReplicaSet:
    def __init__(self, state: ParallelState) -> None:
        self.state = state
        self._active = [0] * state.dp_size

    def observe(self, data_rank: int, delta: int) -> None:
        if not 0 <= data_rank < self.state.dp_size:
            raise ValueError("data_rank is outside the data-parallel topology")
        self._active[data_rank] = max(0, self._active[data_rank] + delta)

    def snapshot(self) -> tuple[Replica, ...]:
        return tuple(
            Replica(rank, self.state.pipeline_rank, self.state.tensor_rank, active)
            for rank, active in enumerate(self._active)
        )
