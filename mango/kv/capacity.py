"""Pure KV sizing arithmetic; the runtime supplies device memory observations."""

import math
from dataclasses import dataclass


class KVCapacityError(ValueError):
    """A single request cannot fit even if all other requests release their KV."""


@dataclass(frozen=True, slots=True)
class KVCapacity:
    num_blocks: int
    bytes_per_block: int
    budget_bytes: int
    reserve_bytes: int
    model_bytes: int
    automatic: bool


def estimate_capacity(
    *,
    bytes_per_block: int,
    num_blocks: int | None,
    total_bytes: int = 0,
    free_bytes: int = 0,
    allocated_bytes: int = 0,
    utilization: float = 0.9,
    reserve_bytes: int = 0,
    model_bytes: int = 0,
) -> KVCapacity:
    """Respect both process target and device free memory, minus workspace headroom.

    Observed allocated memory already includes loaded model weights. Explicit
    blocks take precedence; CUDA OOM remains possible if other processes grow.
    """
    if bytes_per_block <= 0 or reserve_bytes < 0:
        raise ValueError("positive block bytes and nonnegative memory reserve required")
    if not math.isfinite(utilization) or not 0 < utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if num_blocks is not None:
        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool) or num_blocks <= 0:
            raise ValueError("num_blocks must be a positive integer or None")
        return KVCapacity(
            num_blocks,
            bytes_per_block,
            num_blocks * bytes_per_block,
            reserve_bytes,
            model_bytes,
            False,
        )
    if min(total_bytes, free_bytes, allocated_bytes) < 0 or total_bytes <= 0:
        raise ValueError("automatic KV capacity requires CUDA memory observations")
    budget = max(
        0, min(free_bytes, int(total_bytes * utilization) - allocated_bytes) - reserve_bytes
    )
    blocks = budget // bytes_per_block
    if blocks < 1:
        raise MemoryError("KV memory budget cannot fit one block after workspace/graph reserve")
    return KVCapacity(blocks, bytes_per_block, budget, reserve_bytes, model_bytes, True)


def validate_capacity_options(
    num_blocks,
    utilization,
    reserve_mb,
    kv_policy,
    capacity_action,
    max_wait_seconds,
    request_timeout_seconds,
):
    if num_blocks is not None and (
        not isinstance(num_blocks, int) or isinstance(num_blocks, bool) or num_blocks <= 0
    ):
        raise ValueError("num_blocks must be a positive integer or None")
    if not math.isfinite(utilization) or not 0 < utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if not math.isfinite(reserve_mb) or reserve_mb < 0:
        raise ValueError("memory_reserve_mb must be finite and nonnegative")
    if kv_policy not in {"reserved", "dynamic"}:
        raise ValueError("kv_policy must be reserved or dynamic")
    if capacity_action not in {"queue", "reject", "preempt"}:
        raise ValueError("capacity_action must be queue, reject or preempt")
    for name, value in (
        ("max_wait_seconds", max_wait_seconds),
        ("request_timeout_seconds", request_timeout_seconds),
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
