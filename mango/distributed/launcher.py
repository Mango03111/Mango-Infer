"""Launch metadata shared by CLI, torchrun and service entry points."""

from __future__ import annotations

import os
from dataclasses import asdict

from mango.distributed.config import DistributedConfig


def launch_environment(config: DistributedConfig) -> dict[str, str]:
    """Return explicit environment values for a torchrun-compatible launch."""
    values = {
        "RANK": str(config.rank),
        "LOCAL_RANK": str(config.local_rank),
        "WORLD_SIZE": str(config.world_size),
    }
    if config.master_addr is not None:
        values["MASTER_ADDR"] = config.master_addr
    if config.master_port is not None:
        values["MASTER_PORT"] = str(config.master_port)
    return values


def describe_launch(config: DistributedConfig) -> dict[str, object]:
    return {
        "topology": asdict(config),
        "backend": config.resolve_backend(
            device_type="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
        ),
        "rank_coordinates": {
            "tensor": config.tensor_rank,
            "pipeline": config.pipeline_rank,
            "data": config.data_rank,
        },
    }
