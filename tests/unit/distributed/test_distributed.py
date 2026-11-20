"""Distributed topology and parallel layer contracts."""

import torch
from torch import nn

from mango.distributed import DistributedConfig, ParallelTopology
from mango.distributed.dp import DataParallelRouter, ReplicaSet
from mango.distributed.pp import PipelineStage, partition_layers
from mango.distributed.process_group import initialize_parallel_state, shutdown_parallel_state
from mango.distributed.tp import ColumnParallelLinear, RowParallelLinear


def test_config_maps_rank_layout_and_backend():
    config = DistributedConfig(
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        data_parallel_size=2,
        rank=5,
        local_rank=1,
        world_size=8,
    )
    assert (config.tensor_rank, config.pipeline_rank, config.data_rank) == (1, 0, 1)
    assert config.resolve_backend(device_type="cuda") == "nccl"
    assert config.resolve_backend(device_type="cpu") == "gloo"
    topology = ParallelTopology(config)
    assert topology.tensor_ranks == (4, 5)
    assert topology.pipeline_ranks == (5, 7)
    assert topology.data_ranks == (1, 5)


def test_config_rejects_mismatched_world_size():
    try:
        DistributedConfig(tensor_parallel_size=2, world_size=1)
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("mismatched topology was accepted")


def test_pipeline_partition_handles_uneven_layers():
    assert partition_layers(10, 3) == ((0, 4), (4, 7), (7, 10))
    state = initialize_parallel_state(DistributedConfig(pipeline_parallel_size=1))
    try:
        stage = PipelineStage.for_model(state, 10)
        assert (stage.first_layer, stage.last_layer) == (0, 10)
        assert stage.is_first and stage.is_last
    finally:
        shutdown_parallel_state()


def test_data_parallel_router_and_replica_stats():
    state = initialize_parallel_state(DistributedConfig(data_parallel_size=1))
    try:
        router = DataParallelRouter(state)
        assert router.route("request-1").data_rank == 0
        replicas = ReplicaSet(state)
        replicas.observe(0, 2)
        assert replicas.snapshot()[0].active_requests == 2
        replicas.observe(0, -3)
        assert replicas.snapshot()[0].active_requests == 0
    finally:
        shutdown_parallel_state()


def test_parallel_linear_layers_keep_single_rank_values():
    state = initialize_parallel_state(DistributedConfig())
    try:
        source_column = nn.Linear(4, 6, bias=True)
        source_row = nn.Linear(6, 4, bias=True)
        column = ColumnParallelLinear(source_column, state)
        row = RowParallelLinear(source_row, state)
        x = torch.randn(3, 4)
        torch.testing.assert_close(column(x), source_column(x))
        torch.testing.assert_close(row(column(x)), source_row(column(x)))
    finally:
        shutdown_parallel_state()


def test_result_aggregator_rejects_conflicting_terminal_results():
    from mango.distributed.dp import ReplicaResult, ResultAggregator

    aggregator = ResultAggregator()
    result = ReplicaResult("req-1", 0, (1, 2), "length")
    aggregator.add(result)
    aggregator.add(result)
    assert aggregator.get("req-1") == result
    try:
        aggregator.add(ReplicaResult("req-1", 1, (3,), "length"))
    except ValueError as exc:
        assert "duplicate result" in str(exc)
    else:
        raise AssertionError("conflicting replica result was accepted")
