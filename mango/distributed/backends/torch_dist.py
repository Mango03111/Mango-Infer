"""Small adapter around :mod:`torch.distributed`."""

from __future__ import annotations

import os
from contextlib import suppress

import torch
import torch.distributed as dist

from mango.distributed.config import DistributedConfig


def is_available() -> bool:
    return dist.is_available()


def initialize(config: DistributedConfig, *, device_type: str) -> None:
    """Initialize one process group when the topology has multiple ranks."""
    if not config.is_distributed or dist.is_initialized():
        return
    if not is_available():
        raise RuntimeError("PyTorch was built without torch.distributed support")
    backend = config.resolve_backend(device_type=device_type)
    if backend == "nccl" and not torch.cuda.is_available():
        raise RuntimeError("NCCL requires CUDA")
    if backend == "hccl":
        raise RuntimeError("HCCL is unavailable in the NVIDIA CUDA backend")
    if config.master_addr is not None:
        os.environ.setdefault("MASTER_ADDR", config.master_addr)
    if config.master_port is not None:
        os.environ.setdefault("MASTER_PORT", str(config.master_port))
    if "MASTER_ADDR" not in os.environ or "MASTER_PORT" not in os.environ:
        raise RuntimeError("MASTER_ADDR and MASTER_PORT are required for distributed launch")
    if backend == "nccl":
        torch.cuda.set_device(config.local_rank)
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=config.rank,
        world_size=config.world_size,
    )


def destroy() -> None:
    if dist.is_available() and dist.is_initialized():
        with suppress(Exception):
            dist.destroy_process_group()
