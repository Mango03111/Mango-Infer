from __future__ import annotations

import pytest

from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.control import Request, RequestStatus
from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker


def make_core(tiny_dense_runner):
    runtime = SingleGPURuntime(
        tiny_dense_runner,
        RuntimeConfig(
            context_length=64,
            block_size=2,
            num_blocks=32,
            max_batch_size=2,
            token_budget=8,
        ),
    )
    runtime.eos = set()
    return EngineCore(SingleGPUWorker(runtime))


def test_engine_core_drives_worker_lifecycle(tiny_dense_runner):
    core = make_core(tiny_dense_runner)
    request = Request("req-1", "hello", max_new_tokens=3, prompt_token_ids=(1, 2, 3))
    core.submit(request)

    try:
        completed = core.run()
        assert completed == (request,)
        assert request.status == RequestStatus.FINISHED
        assert len(request.generated_token_ids) == 3
        assert request.prompt_token_ids == (1, 2, 3)
        assert core.metrics["scheduled_steps"] > 0
    finally:
        core.close()


def test_engine_core_cancel_waiting_request(tiny_dense_runner):
    core = make_core(tiny_dense_runner)
    request = Request("req-1", "hello", prompt_token_ids=(1, 2))
    core.submit(request)

    try:
        assert core.cancel(request.request_id).status == RequestStatus.CANCELLED
        assert not core.has_unfinished
    finally:
        core.close()


def test_engine_core_marks_executor_failure(tiny_dense_runner, monkeypatch):
    core = make_core(tiny_dense_runner)
    request = Request("req-1", "hello", prompt_token_ids=(1, 2))
    core.submit(request)

    def fail():
        raise RuntimeError("worker failed")

    monkeypatch.setattr(core.executor, "step", fail)
    with pytest.raises(RuntimeError, match="worker failed"):
        core.step()
    assert request.status == RequestStatus.FAILED
    assert request.error == "worker failed"
    core.close()


def test_engine_can_keep_legacy_scheduler_only_mode():
    engine = Engine(EngineArgs(model="local"))
    request_id = engine.submit("hello")
    request = engine.next_request()
    assert request is not None
    assert request.request_id == request_id
    with pytest.raises(RuntimeError, match="no executor"):
        engine.step()


def test_worker_encodes_chat_prompt_when_ids_are_not_precomputed(tiny_dense_runner):
    class StubTokenizer:
        def encode_chat(self, messages):
            assert list(messages) == [{"role": "user", "content": "hello"}]
            return [1, 2, 3]

    worker = SingleGPUWorker.from_runner(
        tiny_dense_runner,
        RuntimeConfig(context_length=64, block_size=2, num_blocks=32, token_budget=8),
        tokenizer=StubTokenizer(),
    )
    worker.runtime.eos = set()
    core = EngineCore(worker)
    request = Request("req-1", "hello", max_new_tokens=1)
    core.submit(request)
    try:
        core.run()
        assert request.prompt_token_ids == (1, 2, 3)
        assert request.status == RequestStatus.FINISHED
    finally:
        core.close()


def test_engine_core_close_cancels_inflight_requests(tiny_dense_runner):
    core = make_core(tiny_dense_runner)
    request = Request("req-1", "hello", max_new_tokens=8, prompt_token_ids=(1, 2, 3))
    core.submit(request)
    core.step()
    assert request.status in {RequestStatus.PREFILLING, RequestStatus.DECODE_READY, RequestStatus.DECODING}
    core.close()
    assert request.status == RequestStatus.CANCELLED
    assert core.metrics["cancelled_requests"] == 1
    with pytest.raises(RuntimeError, match="closed"):
        core.step()


def test_engine_generate_returns_decoded_output(tiny_dense_runner):
    class StubTokenizer:
        def encode_chat(self, messages):
            return [1, 2, 3]

        def decode(self, token_ids):
            return "decoded:" + ",".join(str(token_id) for token_id in token_ids)

    worker = SingleGPUWorker.from_runner(
        tiny_dense_runner,
        RuntimeConfig(context_length=64, block_size=2, num_blocks=32, token_budget=8),
        tokenizer=StubTokenizer(),
    )
    worker.runtime.eos = set()
    engine = Engine(EngineArgs(model="local"), core=EngineCore(worker))
    try:
        output = engine.generate("hello", max_new_tokens=2)
        assert output.status == RequestStatus.FINISHED
        assert output.prompt_token_count == 3
        assert len(output.token_ids) == 2
        assert output.text.startswith("decoded:")
    finally:
        engine.close()
