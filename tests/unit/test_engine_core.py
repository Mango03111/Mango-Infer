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

    def fail(plan):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(core.executor, "execute", fail)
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
    assert request.status in {
        RequestStatus.PREFILLING,
        RequestStatus.DECODE_READY,
        RequestStatus.DECODING,
    }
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


def test_sequential_requests_count_once_and_bound_history(tiny_dense_runner):
    from mango.control import Scheduler

    core = make_core(tiny_dense_runner)
    core.scheduler = Scheduler(max_completed_requests=4)
    requests = []
    try:
        for index in range(100):
            request = Request(str(index), "hello", max_new_tokens=2, prompt_token_ids=(1, 2))
            core.submit(request)
            assert core.run() == (request,)
            requests.append(request)
            assert core.metrics["completed_requests"] == index + 1
            assert core.metrics["worker_requests"] == 0
            assert core.metrics["worker_unfinished"] == 0
            assert core.metrics["runtime_retained_results"] == 0
            assert core.metrics["kv_free_blocks"] == 32
            assert core.metrics["kv_reserved_blocks"] == 0
            assert core.metrics["retained_results"] <= 4
            assert not core.executor.runtime.requests
        assert all(len(r.generated_token_ids) == 2 for r in requests)
        assert not core.has_unfinished
        assert core.scheduler.active_count == 0
        assert len(core.scheduler) == 4
        assert not core.scheduler._waiting
        with pytest.raises(KeyError):
            core.get("0")
        assert core.get("99") is requests[-1]
    finally:
        core.close()


def test_duplicate_and_evicted_events_do_not_mutate_or_recount(tiny_dense_runner):
    from mango.control import Scheduler
    from mango.engine.executor import WorkerResult

    core = make_core(tiny_dense_runner)
    core.scheduler = Scheduler(max_completed_requests=1)
    one = Request("one", "hello", max_new_tokens=1, prompt_token_ids=(1,))
    two = Request("two", "hello", max_new_tokens=1, prompt_token_ids=(2,))
    try:
        for request in (one, two):
            core.submit(request)
            core.run()
            duplicate = WorkerResult(request.request_id, (42,), cached_tokens=1, finished=True)
            assert core._apply_results((duplicate, duplicate)) == ()
        assert core._apply_results((WorkerResult("one", (42,), finished=True),)) == ()
        assert len(one.generated_token_ids) == len(two.generated_token_ids) == 1
        assert core.metrics["completed_requests"] == 2
        assert core.executor.step() == ()
    finally:
        core.close()


@pytest.mark.parametrize("when", ["waiting", "prefill", "decode"])
def test_cancel_is_idempotent_and_reclaims_pages(tiny_dense_runner, when):
    from mango.engine.executor import WorkerResult

    core = make_core(tiny_dense_runner)
    core.executor.runtime.config = RuntimeConfig(
        context_length=64, block_size=2, num_blocks=32, max_batch_size=2, token_budget=1
    )
    request = Request("cancel", "hello", max_new_tokens=8, prompt_token_ids=(1, 2, 3))
    core.submit(request)
    try:
        if when != "waiting":
            core.step()
        if when == "decode":
            while not request.generated_token_ids:
                core.step()
        before = list(request.generated_token_ids)
        core.cancel("cancel")
        core.cancel("cancel")
        assert core._apply_results((WorkerResult("cancel", (42,), finished=True),)) == ()
        assert request.generated_token_ids == before
        assert core.metrics["cancelled_requests"] == 1
        assert core.metrics["worker_requests"] == 0
        assert core.metrics["kv_free_blocks"] == 32
        assert core.metrics["kv_reserved_blocks"] == 0
        assert not core.executor.runtime.has_unfinished()
        assert not core.scheduler._waiting
    finally:
        core.close()
    core.close()
    assert core.metrics["cancelled_requests"] == 1


def test_invalid_admission_is_rejected_without_failing_other_requests(tiny_dense_runner):
    core = make_core(tiny_dense_runner)
    requests = [
        Request("good", "hello", prompt_token_ids=(1, 2)),
        Request("bad", "hello", prompt_token_ids=(64,)),
        Request("waiting", "hello", prompt_token_ids=(3,)),
    ]
    for request in requests:
        core.submit(request)
    try:
        core.run()
        assert requests[0].status == requests[2].status == RequestStatus.FINISHED
        assert requests[1].status == RequestStatus.REJECTED
        assert "vocabulary" in requests[1].error
        assert core.metrics["failed_requests"] == 0
        assert core.metrics["rejected_requests"] == 1
        assert core.metrics["completed_requests"] == 2
        assert core.metrics["unfinished_requests"] == 0
        assert core.metrics["worker_requests"] == 0
        assert core.metrics["kv_free_blocks"] == 32
        assert not core.executor.runtime.requests
        assert not core.scheduler._waiting
        later = Request("later", "hello", max_new_tokens=1, prompt_token_ids=(1,))
        core.submit(later)
        core.run()
        assert later.status == RequestStatus.FINISHED
        assert core.metrics["completed_requests"] == 3
    finally:
        core.close()


@pytest.mark.parametrize("when", ["prefill", "decode"])
def test_execution_error_releases_allocated_pages_and_allows_recovery(
    tiny_dense_runner, monkeypatch, when
):
    core = make_core(tiny_dense_runner)
    runtime = core.executor.runtime
    request = Request("failed", "hello", max_new_tokens=4, prompt_token_ids=(1, 2))
    core.submit(request)
    if when == "decode":
        core.step()
        assert runtime.pool.manager.free_blocks < 32
    original = runtime.model.forward

    def fail(*args, **kwargs):
        raise RuntimeError("injected model failure")

    monkeypatch.setattr(runtime.model, "forward", fail)
    try:
        with pytest.raises(RuntimeError, match="injected model failure"):
            core.step()
        assert request.status == RequestStatus.FAILED
        assert request.error == "injected model failure"
        assert core.metrics["failed_requests"] == 1
        assert core.metrics["worker_requests"] == 0
        assert core.metrics["runtime_retained_results"] == 0
        assert core.metrics["kv_free_blocks"] == 32
        assert core.metrics["kv_reserved_blocks"] == 0
        monkeypatch.setattr(runtime.model, "forward", original)
        core.submit(Request("recovered", "hello", max_new_tokens=1, prompt_token_ids=(2,)))
        core.run()
        assert core.metrics["completed_requests"] == 1
        assert core.metrics["failed_requests"] == 1
    finally:
        core.close()


def test_terminal_failure_without_error_counts_as_failure(tiny_dense_runner, monkeypatch):
    from mango.engine.executor import WorkerResult

    core = make_core(tiny_dense_runner)
    request = Request("failed", "hello", prompt_token_ids=(1,))
    core.submit(request)
    monkeypatch.setattr(
        core.executor,
        "execute",
        lambda plan: (WorkerResult("failed", finished=True, finish_reason="failed"),),
    )
    try:
        core.step()
        assert request.status == RequestStatus.FAILED
        assert core.metrics["failed_requests"] == 1
        assert core.metrics["completed_requests"] == 0
        assert core.metrics["worker_requests"] == 0
        assert not core.executor.runtime.requests
    finally:
        core.close()


def test_public_result_release_and_scheduler_configuration(tiny_dense_runner):
    from mango.control import Scheduler

    scheduler = Scheduler(max_completed_requests=2)
    core = EngineCore(make_core(tiny_dense_runner).executor, scheduler)
    engine = Engine(EngineArgs(model="local"), core=core)
    assert core.scheduler is scheduler
    request_id = engine.submit_tokens((1, 2), max_new_tokens=1)
    with pytest.raises(ValueError, match="unfinished"):
        engine.release(request_id)
    try:
        engine.wait(request_id)
        output = engine.output(request_id)
        engine.release(request_id)
        assert len(output.token_ids) == 1
        assert engine.metrics["retained_results"] == 0
        with pytest.raises(KeyError, match="unknown"):
            engine.output(request_id)
    finally:
        engine.close()


def test_duplicate_terminal_events_in_one_step_are_filtered(tiny_dense_runner, monkeypatch):
    from mango.engine.executor import WorkerResult

    core = make_core(tiny_dense_runner)
    request = Request("once", "hello", max_new_tokens=1, prompt_token_ids=(1,))
    core.submit(request)
    original_step = core.executor.execute

    def repeated_step(plan):
        results = original_step(plan)
        return results + results + (WorkerResult("unknown", finished=True),)

    monkeypatch.setattr(core.executor, "execute", repeated_step)
    try:
        results = core.step()
        assert len(results) == 1
        assert len(request.generated_token_ids) == 1
        assert core.metrics["completed_requests"] == 1
    finally:
        core.close()


@pytest.mark.parametrize("close_error", [False, True])
def test_failed_cancellation_closes_executor_and_preserves_execution_error(
    tiny_dense_runner, monkeypatch, close_error
):
    core = make_core(tiny_dense_runner)
    request = Request("failed", "hello", prompt_token_ids=(1, 2))
    core.submit(request)
    core.step()

    def fail_step(plan):
        raise RuntimeError("original execution error")

    def fail_cancel(request_id):
        raise RuntimeError("secondary cancellation error")

    monkeypatch.setattr(core.executor, "execute", fail_step)
    monkeypatch.setattr(core.executor, "cancel", fail_cancel)
    if close_error:
        original_close = core.executor.close

        def fail_close():
            original_close()
            raise RuntimeError("secondary close error")

        monkeypatch.setattr(core.executor, "close", fail_close)
    with pytest.raises(RuntimeError, match="original execution error"):
        core.step()
    assert request.error == "original execution error"
    assert core.metrics["failed_requests"] == 1
    assert core.metrics["worker_requests"] == 0
    assert core.metrics["kv_free_blocks"] == 32
    with pytest.raises(RuntimeError, match="closed"):
        core.submit(Request("later", "hello"))
    core.close()


def test_close_retires_active_and_queued_work_with_small_history(tiny_dense_runner):
    from mango.control import Scheduler

    core = make_core(tiny_dense_runner)
    core.scheduler = Scheduler(max_completed_requests=1)
    requests = [Request(str(i), "hello", prompt_token_ids=(1, 2)) for i in range(4)]
    for request in requests:
        core.submit(request)
    core.step()
    core.close()
    core.close()
    assert all(request.status == RequestStatus.CANCELLED for request in requests)
    assert core.metrics["cancelled_requests"] == 4
    assert core.metrics["worker_requests"] == 0
    assert core.metrics["kv_free_blocks"] == 32
    assert core.metrics["retained_results"] == 1
    assert not core.executor.runtime.requests
    assert not core.executor.runtime.waiting
    assert not core.scheduler._waiting


def test_batch_larger_than_history_preserves_current_run_results(tiny_dense_runner):
    from mango.control import Scheduler

    worker = SingleGPUWorker.from_runner(
        tiny_dense_runner,
        RuntimeConfig(
            context_length=64,
            block_size=2,
            num_blocks=32,
            max_batch_size=4,
            token_budget=8,
            max_completed_requests=1,
        ),
    )
    worker.runtime.eos = set()
    core = EngineCore(worker, Scheduler(max_completed_requests=1))
    requests = [
        Request(str(i), "hello", max_new_tokens=1, prompt_token_ids=(i + 1,)) for i in range(4)
    ]
    for request in requests:
        core.submit(request)
    try:
        assert core.run() == tuple(requests)
        assert all(request.status == RequestStatus.FINISHED for request in requests)
        assert all(len(request.generated_token_ids) == 1 for request in requests)
        assert core.metrics["completed_requests"] == 4
        assert core.metrics["retained_results"] == 1
        assert core.metrics["runtime_retained_results"] == 0
        assert core.metrics["worker_requests"] == 0
    finally:
        core.close()
