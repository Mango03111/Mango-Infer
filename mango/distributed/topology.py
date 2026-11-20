"""Logical rank topology helpers."""

from __future__ import annotations

from dataclasses import dataclass

from mango.distributed.config import DistributedConfig


@dataclass(frozen=True, slots=True)
class ParallelTopology:
    """Rank groups derived from one validated distributed configuration."""

    config: DistributedConfig

    @property
    def tensor_ranks(self) -> tuple[int, ...]:
        c = self.config
        return tuple(
            c.rank_for(c.data_rank, c.pipeline_rank, rank,
                       tensor_parallel_size=c.tensor_parallel_size,
                       pipeline_parallel_size=c.pipeline_parallel_size)
            for rank in range(c.tensor_parallel_size)
        )

    @property
    def pipeline_ranks(self) -> tuple[int, ...]:
        c = self.config
        return tuple(
            c.rank_for(c.data_rank, rank, c.tensor_rank,
                       tensor_parallel_size=c.tensor_parallel_size,
                       pipeline_parallel_size=c.pipeline_parallel_size)
            for rank in range(c.pipeline_parallel_size)
        )

    @property
    def data_ranks(self) -> tuple[int, ...]:
        c = self.config
        return tuple(
            c.rank_for(rank, c.pipeline_rank, c.tensor_rank,
                       tensor_parallel_size=c.tensor_parallel_size,
                       pipeline_parallel_size=c.pipeline_parallel_size)
            for rank in range(c.data_parallel_size)
        )

    def stage_layers(self, num_layers: int) -> tuple[int, int]:
        """Return the half-open layer interval owned by this pipeline rank."""
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        rank = self.config.pipeline_rank
        stages = self.config.pipeline_parallel_size
        base, remainder = divmod(num_layers, stages)
        start = rank * base + min(rank, remainder)
        stop = start + base + (1 if rank < remainder else 0)
        return start, stop
