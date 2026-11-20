"""Configuration and rank discovery for multi-process execution."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DistributedConfig:
    """Validated TP/PP/DP topology for one worker process.

    The rank layout is ``[data parallel][pipeline stage][tensor rank]``.  This
    keeps tensor-parallel peers adjacent and makes the mapping deterministic for
    both ``torchrun`` and programmatic launchers.
    """

    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    backend: str = "auto"
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    master_addr: str | None = None
    master_port: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "world_size",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError("rank must be within world_size")
        if self.local_rank < 0:
            raise ValueError("local_rank must be non-negative")
        if self.backend not in {"auto", "nccl", "gloo", "hccl"}:
            raise ValueError("backend must be auto, nccl, gloo or hccl")
        if self.master_port is not None and not 1 <= self.master_port <= 65535:
            raise ValueError("master_port must be between 1 and 65535")
        expected = self.expected_world_size
        if self.world_size != expected:
            raise ValueError(
                f"world_size={self.world_size} does not match TP*PP*DP={expected}"
            )

    @property
    def expected_world_size(self) -> int:
        return (
            self.tensor_parallel_size
            * self.pipeline_parallel_size
            * self.data_parallel_size
        )

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def tensor_rank(self) -> int:
        return self.rank % self.tensor_parallel_size

    @property
    def pipeline_rank(self) -> int:
        return (self.rank // self.tensor_parallel_size) % self.pipeline_parallel_size

    @property
    def data_rank(self) -> int:
        return self.rank // (self.tensor_parallel_size * self.pipeline_parallel_size)

    @staticmethod
    def rank_for(data_rank: int, pipeline_rank: int, tensor_rank: int, *,
                 tensor_parallel_size: int, pipeline_parallel_size: int) -> int:
        if not 0 <= tensor_rank < tensor_parallel_size:
            raise ValueError("tensor_rank is outside the topology")
        if not 0 <= pipeline_rank < pipeline_parallel_size:
            raise ValueError("pipeline_rank is outside the topology")
        return (data_rank * pipeline_parallel_size + pipeline_rank) * tensor_parallel_size + tensor_rank

    @classmethod
    def from_environment(
        cls,
        *,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        data_parallel_size: int = 1,
        backend: str = "auto",
        master_addr: str | None = None,
        master_port: int | None = None,
    ) -> DistributedConfig:
        expected = tensor_parallel_size * pipeline_parallel_size * data_parallel_size
        world_size = int(os.environ.get("WORLD_SIZE", str(expected)))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if world_size != expected:
            raise ValueError(
                f"WORLD_SIZE={world_size} does not match TP*PP*DP={expected}"
            )
        return cls(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            data_parallel_size=data_parallel_size,
            backend=backend,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

    def resolve_backend(self, *, device_type: str) -> str:
        if self.backend != "auto":
            return self.backend
        return "nccl" if device_type == "cuda" else "gloo"
