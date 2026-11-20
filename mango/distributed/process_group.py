"""Process-group construction and lifecycle."""

from __future__ import annotations

from dataclasses import dataclass

import torch.distributed as dist

from mango.distributed.backends.torch_dist import destroy, initialize
from mango.distributed.config import DistributedConfig
from mango.distributed.topology import ParallelTopology


@dataclass(slots=True)
class ParallelState:
    """Selected process groups for the current rank."""

    config: DistributedConfig
    topology: ParallelTopology
    world_group: object | None = None
    tensor_group: object | None = None
    pipeline_group: object | None = None
    data_group: object | None = None

    @property
    def rank(self) -> int:
        return self.config.rank

    @property
    def local_rank(self) -> int:
        return self.config.local_rank

    @property
    def tensor_rank(self) -> int:
        return self.config.tensor_rank

    @property
    def pipeline_rank(self) -> int:
        return self.config.pipeline_rank

    @property
    def data_rank(self) -> int:
        return self.config.data_rank

    @property
    def tp_size(self) -> int:
        return self.config.tensor_parallel_size

    @property
    def pp_size(self) -> int:
        return self.config.pipeline_parallel_size

    @property
    def dp_size(self) -> int:
        return self.config.data_parallel_size

    @property
    def is_distributed(self) -> bool:
        return self.config.is_distributed


def _new_groups(config: DistributedConfig, topology: ParallelTopology):
    if not config.is_distributed:
        return None, None, None, None
    world = dist.group.WORLD
    tensor_group = pipeline_group = data_group = None
    # Every rank creates groups in the same order. Only its selected group is kept.
    for data_rank in range(config.data_parallel_size):
        for pipeline_rank in range(config.pipeline_parallel_size):
            ranks = tuple(
                config.rank_for(data_rank, pipeline_rank, tensor_rank,
                                tensor_parallel_size=config.tensor_parallel_size,
                                pipeline_parallel_size=config.pipeline_parallel_size)
                for tensor_rank in range(config.tensor_parallel_size)
            )
            group = dist.new_group(ranks=ranks)
            if ranks == topology.tensor_ranks:
                tensor_group = group
    for data_rank in range(config.data_parallel_size):
        for tensor_rank in range(config.tensor_parallel_size):
            ranks = tuple(
                config.rank_for(data_rank, pipeline_rank, tensor_rank,
                                tensor_parallel_size=config.tensor_parallel_size,
                                pipeline_parallel_size=config.pipeline_parallel_size)
                for pipeline_rank in range(config.pipeline_parallel_size)
            )
            group = dist.new_group(ranks=ranks)
            if ranks == topology.pipeline_ranks:
                pipeline_group = group
    for pipeline_rank in range(config.pipeline_parallel_size):
        for tensor_rank in range(config.tensor_parallel_size):
            ranks = tuple(
                config.rank_for(data_rank, pipeline_rank, tensor_rank,
                                tensor_parallel_size=config.tensor_parallel_size,
                                pipeline_parallel_size=config.pipeline_parallel_size)
                for data_rank in range(config.data_parallel_size)
            )
            group = dist.new_group(ranks=ranks)
            if ranks == topology.data_ranks:
                data_group = group
    return world, tensor_group, pipeline_group, data_group


def initialize_parallel_state(
    config: DistributedConfig, *, device_type: str = "cpu"
) -> ParallelState:
    initialize(config, device_type=device_type)
    topology = ParallelTopology(config)
    groups = _new_groups(config, topology)
    return ParallelState(config, topology, *groups)


def shutdown_parallel_state() -> None:
    destroy()
