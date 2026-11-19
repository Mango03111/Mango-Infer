import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
COMPOSE = ["docker", "compose", "-p", "mango-test", "-f", str(ROOT / "docker/compose.yaml")]


@pytest.fixture
def compose_env(tmp_path):
    if shutil.which("docker") is None or subprocess.run(
        ["docker", "compose", "version"], capture_output=True, check=False
    ).returncode:
        pytest.skip("Docker Compose is not installed")
    return {
        **{key: value for key, value in os.environ.items() if not key.startswith("MANGO_")},
        "MANGO_IMAGE": "mango-infer:test",
        "MANGO_MODEL_DIR": str(tmp_path),
        "MANGO_GPU_ID": "GPU-test-device",
        "MANGO_MODEL": "/models/checkpoint",
    }


def test_compose_resolves_single_gpu_mounts_and_distinct_ports(compose_env):
    result = subprocess.run(
        [*COMPOSE, "config", "--format", "json"],
        env={**compose_env, "MANGO_PORT": "8123", "MANGO_CONTAINER_PORT": "8124"},
        text=True,
        capture_output=True,
        check=True,
    )
    config = json.loads(result.stdout)
    service = config["services"]["mango-infer"]
    assert service["image"] == "mango-infer:test"
    assert "build" not in service
    assert service.get("command") is None
    assert "gpus" not in service
    devices = service["deploy"]["resources"]["reservations"]["devices"]
    assert devices == [{"capabilities": ["gpu"], "driver": "nvidia", "device_ids": ["GPU-test-device"]}]
    assert "NVIDIA_VISIBLE_DEVICES" not in service["environment"]
    assert service["environment"]["MANGO_DEVICE"] == "cuda:0"
    assert service["environment"]["MANGO_PORT"] == "8124"
    assert service["ports"][0]["host_ip"] == "127.0.0.1"
    assert str(service["ports"][0]["target"]) == "8124"
    assert str(service["ports"][0]["published"]) == "8123"
    mounts = {mount["target"]: mount for mount in service["volumes"]}
    assert mounts["/models"]["source"] == compose_env["MANGO_MODEL_DIR"]
    assert mounts["/models"]["read_only"] is True
    assert mounts["/models"]["bind"]["create_host_path"] is False
    assert mounts["/cache"]["source"] == "mango-cache"
    assert config["volumes"]["mango-cache"]["name"] == "mango-test-mango-cache"


@pytest.mark.parametrize("missing", ["MANGO_IMAGE", "MANGO_MODEL_DIR", "MANGO_GPU_ID", "MANGO_MODEL"])
def test_compose_requires_explicit_inputs(compose_env, missing):
    del compose_env[missing]
    result = subprocess.run(
        [*COMPOSE, "config"], env=compose_env, text=True, capture_output=True, check=False,
    )
    assert result.returncode != 0
    assert missing in result.stderr


@pytest.mark.parametrize("with_config", [True, False])
def test_host_launch_preserves_args_and_only_uses_explicit_config(tmp_path, with_config):
    fake_python = tmp_path / "fake-python"
    fake_python.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    fake_python.chmod(0o755)
    log_file = tmp_path / "mango.log"
    config = str(tmp_path / "config.toml") if with_config else ""
    result = subprocess.run(
        [str(ROOT / "scripts/mango-serve-start"), "--port", "8123"],
        env={
            **os.environ,
            "MANGO_PYTHON": str(fake_python),
            "MANGO_CONFIG": config,
            "MANGO_LOG_FILE": str(log_file),
            "MANGO_PID_FILE": str(tmp_path / "mango.pid"),
        },
        text=True,
        capture_output=True,
        check=True,
    )
    args = result.stdout.splitlines()
    assert ("--config" in args) is with_config
    if with_config:
        assert args[args.index("--config") + 1] == config
    assert args[-2:] == ["--port", "8123"]
    assert log_file.read_text(encoding="utf-8") == result.stdout


def test_log_script_prefers_container_and_validates_line_count(tmp_path):
    fake_docker = tmp_path / "docker"
    fake_docker.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\"\n", encoding="utf-8")
    fake_docker.chmod(0o755)
    host_log = tmp_path / "host.log"
    host_log.touch()
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "MANGO_CONTAINER_NAME": "mango-test",
        "MANGO_LOG_FILE": str(host_log),
        "MANGO_LOG_LINES": "7",
    }
    cmd = [str(ROOT / "scripts/mango-serve-logs")]
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True, timeout=5)
    assert result.stdout.strip() == "logs -f --tail 7 mango-test"

    result = subprocess.run(
        cmd, env={**env, "MANGO_LOG_LINES": "invalid"}, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 2
    assert "MANGO_LOG_LINES" in result.stderr
