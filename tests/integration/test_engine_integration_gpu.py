"""End-to-end validation through the public Engine API."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig
from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker
from mango.models import Tokenizer

pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1", reason="set MANGO_GPU_TESTS=1 on a free CUDA device"
)


@pytest.fixture(scope="module")
def engine_and_runner():
    path = Path(os.environ.get("MANGO_TEST_MODEL", "/home/antl/llm_model/Qwen3-0.6B"))
    if not torch.cuda.is_available() or not path.is_dir():
        pytest.skip("CUDA and a local Qwen3 checkpoint are required")
    runner = ModelRunner.from_pretrained(path, device="cuda:0")
    tokenizer = Tokenizer.from_pretrained(str(path))
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=512,
            block_size=256,
            num_blocks=8,
            max_batch_size=2,
            token_budget=128,
            attention_backend="sdpa",
        ),
        tokenizer=tokenizer,
    )
    worker.runtime.eos = set()
    engine = Engine(
        EngineArgs(model=str(path), device="cuda:0", max_batch_size=2),
        core=EngineCore(worker),
    )
    try:
        yield engine, runner, tokenizer
    finally:
        engine.close()


def test_public_engine_matches_reference_for_continuous_requests(engine_and_runner):
    engine, runner, tokenizer = engine_and_runner
    prompts = ["请解释 KV Cache。", "请解释 Prefill 和 Decode。"]
    expected = []
    for prompt in prompts:
        prompt_ids = tokenizer.encode_chat([{"role": "user", "content": prompt}])
        expected.append(
            runner.generate(
                torch.tensor([prompt_ids], device=runner.device),
                max_new_tokens=4,
            )
        )

    request_ids = [engine.submit(prompt, max_new_tokens=4) for prompt in prompts]
    requests = engine.run()
    outputs = [engine.output(request_id) for request_id in request_ids]

    assert [tuple(output.token_ids) for output in outputs] == expected
    assert all(output.status.value == "finished" for output in outputs)
    assert all(len(output.text) > 0 for output in outputs)
    assert all(request.generated_token_ids for request in requests)
    assert engine.metrics["completed_requests"] == 2
    assert engine.metrics["unfinished_requests"] == 0
    assert engine.core.executor.runtime.pool.manager.free_blocks == 8
