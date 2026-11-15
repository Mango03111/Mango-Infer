from dataclasses import fields

import pytest

from mango.compute.runtime import RuntimeConfig
from mango.engine import EngineArgs
from mango.entrypoints.cli import _engine_args, build_parser


@pytest.mark.parametrize("name", ["gpu_metadata", "fused_norm_rope", "fused_add_norm"])
def test_optimization_switches_have_consistent_defaults_and_cli_overrides(name):
    assert name in {field.name for field in fields(RuntimeConfig)}
    assert getattr(EngineArgs(model="test"), name) is True
    assert getattr(RuntimeConfig(), name) is True
    args = _engine_args(
        build_parser().parse_args(["--model", "test", f"--no-{name.replace('_', '-')}"])
    )
    assert getattr(args, name) is False
