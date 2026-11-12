"""Memory budgeting and request lifetime validation."""

import pytest

from mango.engine import EngineArgs
from mango.kv.capacity import estimate_capacity
from mango.kv.kv_layout import KVLayout


def test_auto_capacity_accounts_for_loaded_weights_free_memory_and_headroom():
    args = {
        "bytes_per_block": 100,
        "num_blocks": None,
        "total_bytes": 10000,
        "free_bytes": 8000,
        "allocated_bytes": 2000,
        "utilization": 0.8,
        "reserve_bytes": 1000,
        "model_bytes": 1500,
    }
    result = estimate_capacity(**args)
    assert result.num_blocks == 50 and result.budget_bytes == 5000
    assert result.model_bytes == 1500 and result.automatic
    assert estimate_capacity(**(args | {"free_bytes": 3000})).num_blocks == 20
    with pytest.raises(MemoryError, match="one block"):
        estimate_capacity(**(args | {"free_bytes": 1000}))
    fixed = estimate_capacity(**(args | {"num_blocks": 7}))
    assert fixed.num_blocks == 7 and not fixed.automatic


def test_layout_bytes_agree_with_k_and_v():
    assert KVLayout(28, 8, 128, 256, "bfloat16").bytes_per_block == 2 * 28 * 8 * 128 * 256 * 2


@pytest.mark.parametrize(
    "changes",
    [
        {"num_blocks": 0},
        {"num_blocks": 0.5},
        {"num_blocks": True},
        {"gpu_memory_utilization": float("nan")},
        {"gpu_memory_utilization": 1.1},
        {"memory_reserve_mb": -1},
        {"kv_policy": "other"},
        {"capacity_action": "other"},
        {"max_wait_seconds": 0},
        {"request_timeout_seconds": float("inf")},
    ],
)
def test_config_rejects_invalid_capacity_controls(changes):
    with pytest.raises(ValueError):
        EngineArgs(model="model", **changes)


def test_cli_maps_auto_capacity_and_lifetime_options():
    from mango.entrypoints.cli import _engine_args, build_parser

    options = build_parser().parse_args(
        [
            "--model",
            "local",
            "--num-blocks",
            "auto",
            "--gpu-memory-utilization",
            "0.5",
            "--memory-reserve-mb",
            "1024",
            "--kv-policy",
            "dynamic",
            "--capacity-action",
            "queue",
            "--max-wait-seconds",
            "2",
            "--request-timeout-seconds",
            "30",
        ]
    )
    args = _engine_args(options)
    assert args.num_blocks is None and args.gpu_memory_utilization == 0.5
    assert args.memory_reserve_mb == 1024
    assert args.kv_policy == "dynamic" and args.capacity_action == "queue"
    assert args.max_wait_seconds == 2 and args.request_timeout_seconds == 30
