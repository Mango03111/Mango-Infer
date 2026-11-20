"""Two-process CPU collective smoke tests for the distributed contracts."""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

from mango.distributed import DistributedConfig
from mango.distributed.communication import Communicator
from mango.distributed.process_group import initialize_parallel_state, shutdown_parallel_state
from mango.distributed.tp import ColumnParallelLinear, RowParallelLinear


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _worker(rank: int, port: int) -> None:
    os.environ.update({
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": "2",
    })
    state = initialize_parallel_state(
        DistributedConfig.from_environment(tensor_parallel_size=2, backend="gloo"),
        device_type="cpu",
    )
    try:
        communicator = Communicator(state)
        value = torch.tensor([float(rank + 1)])
        communicator.all_reduce(value)
        torch.testing.assert_close(value, torch.tensor([3.0]))
        pieces = communicator.all_gather(torch.tensor([[float(rank + 1)]]))
        torch.testing.assert_close(pieces, torch.tensor([[1.0, 2.0]]))

        torch.manual_seed(23)
        source_column = nn.Linear(4, 6, bias=True)
        source_row = nn.Linear(6, 4, bias=True)
        column = ColumnParallelLinear(source_column, state)
        row = RowParallelLinear(source_row, state)
        x = torch.randn(2, 4)
        expected = source_row(source_column(x))
        actual = row(column(x))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    finally:
        shutdown_parallel_state()


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed unavailable")
def test_two_process_gloo_collectives_and_tp_layers():
    mp.spawn(_worker, args=(_free_port(),), nprocs=2, join=True)


def _pipeline_worker(rank: int, port: int) -> None:
    os.environ.update({
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": "2",
    })
    state = initialize_parallel_state(
        DistributedConfig.from_environment(pipeline_parallel_size=2, backend="gloo"),
        device_type="cpu",
    )
    try:
        from mango.distributed.pp import PipelineCommunicator

        communicator = PipelineCommunicator(state)
        hidden = torch.full((2, 3), float(rank))
        if state.pipeline_rank == 0:
            communicator.send_forward(hidden)
            communicator.recv_backward(hidden)
            torch.testing.assert_close(hidden, torch.full((2, 3), 1.0))
        else:
            communicator.recv_forward(hidden)
            hidden.add_(1)
            communicator.send_backward(hidden)
    finally:
        shutdown_parallel_state()


def test_two_process_pipeline_boundaries():
    mp.spawn(_pipeline_worker, args=(_free_port(),), nprocs=2, join=True)
