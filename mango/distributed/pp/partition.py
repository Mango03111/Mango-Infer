"""Pipeline layer partitioning."""

from __future__ import annotations

from mango.distributed.topology import ParallelTopology


def partition_layers(num_layers: int, pipeline_size: int) -> tuple[tuple[int, int], ...]:
    if num_layers <= 0 or pipeline_size <= 0:
        raise ValueError("num_layers and pipeline_size must be positive")
    base, remainder = divmod(num_layers, pipeline_size)
    result = []
    start = 0
    for stage in range(pipeline_size):
        stop = start + base + (1 if stage < remainder else 0)
        result.append((start, stop))
        start = stop
    return tuple(result)


def local_layer_range(num_layers: int, topology: ParallelTopology) -> tuple[int, int]:
    return topology.stage_layers(num_layers)
