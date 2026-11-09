"""Engine control-plane validation on a real single GPU."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig
from mango.control import Request, RequestStatus
from mango.engine import EngineCore, SingleGPUWorker

pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1", reason="set MANGO_GPU_TESTS=1 on a free CUDA device"
)


@pytest.fixture(scope="module")
def engine_core():
    path = Path(os.environ.get("MANGO_TEST_MODEL", "/home/antl/llm_model/Qwen3-0.6B"))
    if not torch.cuda.is_available() or not path.is_dir():
        pytest.skip("CUDA and a local checkpoint are required")
    runner = ModelRunner.from_pretrained(path, device="cuda:0")
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=512,
            block_size=256,
            num_blocks=8,
            max_batch_size=2,
            token_budget=128,
        ),
    )
    worker.runtime.eos = set()
    core = EngineCore(worker)
    try:
        yield core
    finally:
        core.close()


def test_engine_core_executes_single_gpu_request(engine_core):
    request = Request(
        "gpu-req-1",
        "control plane smoke test",
        max_new_tokens=2,
        prompt_token_ids=(1, 2, 3, 4),
    )
    engine_core.submit(request)
    engine_core.run()

    assert request.status == RequestStatus.FINISHED
    assert len(request.generated_token_ids) == 2
    assert engine_core.metrics["completed_requests"] == 1
    assert engine_core.metrics["unfinished_requests"] == 0
