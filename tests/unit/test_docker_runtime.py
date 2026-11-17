import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def test_docker_files_do_not_embed_host_specific_resources():
    compose = (ROOT / "docker/compose.yaml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
    assert "/home/antl" not in compose + dockerfile
    assert "NVIDIA_VISIBLE_DEVICES: ${MANGO_GPU_IDS:-all}" in compose
    assert "MANGO_MODEL_DIR:?MANGO_MODEL_DIR must point" in compose
    assert "MANGO_EXTRAS: ${MANGO_EXTRAS:-serve,optimized}" in compose
    assert "TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor" in dockerfile
    assert "TRITON_CACHE_DIR=/cache/triton" in dockerfile
    assert ".[$MANGO_EXTRAS]" in dockerfile


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_compose_config_accepts_injected_model_and_gpu(tmp_path):
    env = os.environ.copy()
    env.update({
        "MANGO_MODEL_DIR": str(tmp_path),
        "MANGO_GPU_IDS": "0,1",
        "MANGO_CACHE_DIR": str(tmp_path / "cache"),
    })
    result = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "docker/compose.yaml"), "config"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "NVIDIA_VISIBLE_DEVICES: 0,1" in result.stdout
    assert f"source: {tmp_path}" in result.stdout
    assert "target: /models" in result.stdout
    assert "read_only: true" in result.stdout
    assert "source: /home/antl/llm_model" not in result.stdout


def test_host_log_script_records_stderr_and_stdout(tmp_path):
    fake_python = tmp_path / "fake-python"
    fake_python.write_text("#!/usr/bin/env bash\necho fake-service-output\n", encoding="utf-8")
    fake_python.chmod(0o755)
    log_file = tmp_path / "mango.log"
    result = subprocess.run(
        [str(ROOT / "scripts/mango-serve-start"), "--port", "8123"],
        cwd=ROOT,
        env={
            **os.environ,
            "MANGO_PYTHON": str(fake_python),
            "MANGO_CONFIG": str(tmp_path / "config.toml"),
            "MANGO_LOG_FILE": str(log_file),
            "MANGO_PID_FILE": str(tmp_path / "mango.pid"),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "fake-service-output" in result.stdout
    assert "fake-service-output" in log_file.read_text(encoding="utf-8")
