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


@pytest.mark.parametrize("mode", ["eager", "graph", "async"])
def test_hundred_sequential_requests_leave_no_active_history(engine_and_runner, mode):
    from mango.control import Scheduler

    _, runner, _ = engine_and_runner
    options = {} if mode == "eager" else {
        "attention_backend": "flash", "cuda_graph": True, "async_decode": mode == "async",
    }
    worker = SingleGPUWorker.from_runner(runner, RuntimeConfig(
        context_length=512, block_size=256, num_blocks=8,
        max_batch_size=2, max_completed_requests=4, **options,
    ))
    worker.runtime.eos = set()
    engine = Engine(
        EngineArgs(model="local", device="cuda:0"),
        core=EngineCore(worker, Scheduler(max_completed_requests=4)),
    )
    expected = runner.generate(torch.tensor([[1, 2, 3]], device=runner.device), max_new_tokens=3)
    try:
        for index in range(100):
            request_id = engine.submit_tokens((1, 2, 3), max_new_tokens=3)
            engine.wait(request_id)
            assert engine.output(request_id).token_ids == expected
            assert engine.metrics["completed_requests"] == index + 1
            assert engine.metrics["retained_results"] <= 4
            assert engine.metrics["worker_requests"] == 0
            assert engine.metrics["runtime_retained_results"] == 0
            assert engine.metrics["kv_free_blocks"] == 8
            assert engine.metrics["kv_reserved_blocks"] == 0
            assert not worker.runtime.requests
            assert worker.runtime._pending is None
        assert engine.metrics["unfinished_requests"] == 0
    finally:
        engine.close()


@pytest.mark.parametrize("terminal", ["eos", "cancel", "close"])
def test_async_terminal_event_clears_pending_work(engine_and_runner, terminal):
    _, runner, _ = engine_and_runner
    worker = SingleGPUWorker.from_runner(runner, RuntimeConfig(
        context_length=512, num_blocks=8, max_batch_size=2,
        attention_backend="flash", cuda_graph=True, async_decode=True,
    ))
    engine = Engine(EngineArgs(model="local", device="cuda:0"), core=EngineCore(worker))
    expected = runner.generate(torch.tensor([[1, 3, 5, 7]], device=runner.device), max_new_tokens=4)
    worker.runtime.eos = {expected[1]} if terminal == "eos" else set()
    try:
        request_id = engine.submit_tokens((1, 3, 5, 7), max_new_tokens=8)
        engine.step()
        engine.step()
        assert worker.runtime._pending is not None
        if terminal == "eos":
            engine.wait(request_id)
            assert engine.output(request_id).token_ids == expected[:2]
            assert engine.metrics["completed_requests"] == 1
            assert worker.runtime.stats["lookahead_steps"] > 0
        elif terminal == "cancel":
            engine.cancel(request_id)
            engine.cancel(request_id)
            assert engine.metrics["cancelled_requests"] == 1
        else:
            engine.close()
            engine.close()
            assert engine.metrics["cancelled_requests"] == 1
        assert worker.runtime._pending is None
        assert not worker.runtime.requests
        assert not worker._requests
        assert worker.runtime.pool.manager.free_blocks == 8
        assert worker.runtime._reserved == 0
    finally:
        engine.close()
