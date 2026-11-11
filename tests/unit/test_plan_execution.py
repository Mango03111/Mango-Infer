"""Execute CPU-generated plans against a real, small dense model."""

from dataclasses import replace

import pytest
import torch

from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.control import PriorityPolicy, Request, RequestStatus, Scheduler
from mango.control.validation import PlanValidationError
from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker


def make_runtime(runner, **changes):
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            **(
                {
                    "context_length": 64,
                    "block_size": 2,
                    "num_blocks": 32,
                    "max_batch_size": 2,
                    "token_budget": 4,
                }
                | changes
            )
        ),
    )
    runtime.eos = set()
    return runtime


@pytest.mark.parametrize("mutation", ["arrival", "cancel", "execute", "other_runtime"])
def test_runtime_rejects_stale_and_foreign_plans_without_side_effects(tiny_dense_runner, mutation):
    runtime = make_runtime(tiny_dense_runner)
    runtime.add_request([1, 2, 3], max_new_tokens=4, request_id="one")
    plan = Scheduler().schedule(runtime.scheduling_snapshot())
    other = None
    try:
        if mutation == "arrival":
            runtime.add_request([2], max_new_tokens=1)
        elif mutation == "cancel":
            runtime.cancel("one")
        elif mutation == "execute":
            runtime.execute(plan)
        else:
            other = make_runtime(tiny_dense_runner)
            plan = replace(plan, runtime_id=other.scheduling_snapshot().runtime_id)
        before = runtime.scheduling_snapshot()
        stats = dict(runtime.stats)
        with pytest.raises(PlanValidationError, match="stale snapshot|different runtime"):
            runtime.execute(plan)
        assert runtime.scheduling_snapshot() == before
        assert runtime.stats == stats
    finally:
        runtime.close()
        if other:
            other.close()


def test_policy_can_select_smaller_prefill_chunks_without_model_changes(tiny_dense_runner):
    class TwoTokenPolicy:
        def schedule(self, state):
            return Scheduler().schedule(
                replace(
                    state,
                    limits=replace(state.limits, token_budget=2),
                )
            )

    runtime = make_runtime(tiny_dense_runner)
    core = EngineCore(SingleGPUWorker(runtime), Scheduler(policy=TwoTokenPolicy()))
    request = Request("one", "hello", 4, prompt_token_ids=(1, 2, 3, 4, 5))
    core.submit(request)
    try:
        core.step()
        assert runtime.requests["one"].cached_tokens == 2
        assert not request.generated_token_ids
        core.run()
        reference = tiny_dense_runner.generate(
            torch.tensor([request.prompt_token_ids]), max_new_tokens=4
        )
        assert tuple(request.generated_token_ids) == reference
        assert core.metrics["kv_free_blocks"] == 32
    finally:
        core.close()


def test_priority_policy_is_used_by_public_engine_submission(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, max_batch_size=1)
    scheduler = Scheduler(policy=PriorityPolicy())
    engine = Engine(EngineArgs(model="local"), core=EngineCore(SingleGPUWorker(runtime), scheduler))
    low = engine.submit_tokens([1, 2], max_new_tokens=3)
    high = engine.submit_tokens([2, 3], max_new_tokens=1, priority=10)
    try:
        engine.step()
        assert engine.get_request(high).status == RequestStatus.FINISHED
        assert not engine.get_request(low).generated_token_ids
        assert engine.get_request(high).priority == 10
        engine.run()
        assert engine.metrics["completed_requests"] == 2
    finally:
        engine.close()


def test_engine_mixed_plan_dynamic_arrival_and_cancellation_matches_reference(tiny_dense_runner):
    class RecordingPolicy:
        def __init__(self):
            self.plans = []

        def schedule(self, state):
            plan = Scheduler().schedule(state)
            self.plans.append(plan)
            return plan

    policy = RecordingPolicy()
    runtime = make_runtime(tiny_dense_runner)
    core = EngineCore(SingleGPUWorker(runtime), Scheduler(policy=policy))
    first = Request("first", "hello", 6, prompt_token_ids=(1, 2, 3))
    second = Request("second", "hello", 4, prompt_token_ids=(4, 5, 6, 7, 8, 9))
    cancelled = Request("cancelled", "hello", 2, prompt_token_ids=(2, 3))
    try:
        core.submit(first)
        core.step()
        core.submit(second)
        core.submit(cancelled)
        core.step()
        assert [batch.phase for batch in policy.plans[-1].batches] == ["decode", "prefill"]
        assert policy.plans[-1].num_scheduled_tokens == 4
        core.cancel(cancelled.request_id)
        core.run()
        for request in (first, second):
            reference = tiny_dense_runner.generate(
                torch.tensor([request.prompt_token_ids]), max_new_tokens=request.max_new_tokens
            )
            assert tuple(request.generated_token_ids) == reference
        assert cancelled.status == RequestStatus.CANCELLED
        assert not cancelled.generated_token_ids
        assert core.metrics["completed_requests"] == 2
        assert core.metrics["cancelled_requests"] == 1
        assert core.metrics["kv_free_blocks"] == 32
    finally:
        core.close()


def test_kv_shortage_queues_and_admits_after_pages_are_reclaimed(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, num_blocks=4)
    core = EngineCore(SingleGPUWorker(runtime))
    first = Request("first", "hello", 3, prompt_token_ids=(1, 2, 3))
    second = Request("second", "hello", 3, prompt_token_ids=(4, 5, 6))
    try:
        core.submit(first)
        core.submit(second)
        core.step()
        state = runtime.scheduling_snapshot()
        assert [r.request_id for r in state.active] == ["first"]
        assert [r.request_id for r in state.waiting] == ["second"]
        assert core.scheduler.schedule(state).blocked[0].reason == "kv_capacity"
        core.run()
        assert first.status == second.status == RequestStatus.FINISHED
        assert core.metrics["kv_free_blocks"] == 4
        assert core.metrics["kv_reserved_blocks"] == 0
    finally:
        core.close()


@pytest.mark.parametrize("failure", ["exception", "empty_plan"])
def test_policy_failure_marks_requests_failed_and_releases_pages(tiny_dense_runner, failure):
    class BrokenPolicy:
        def schedule(self, state):
            if failure == "exception":
                raise RuntimeError("policy failed")
            from mango.control import SchedulePlan

            return SchedulePlan(state.runtime_id, state.version, state.limits.token_budget)

    runtime = make_runtime(tiny_dense_runner)
    core = EngineCore(SingleGPUWorker(runtime))
    request = Request("one", "hello", 4, prompt_token_ids=(1, 2, 3))
    try:
        core.submit(request)
        core.step()
        assert core.metrics["kv_free_blocks"] < 32
        core.scheduler.policy = BrokenPolicy()
        with pytest.raises((RuntimeError, PlanValidationError), match="policy failed|no progress"):
            core.step()
        assert request.status == RequestStatus.FAILED
        assert core.metrics["failed_requests"] == 1
        assert core.metrics["kv_free_blocks"] == 32
        assert core.metrics["kv_reserved_blocks"] == 0
        assert not runtime.requests
    finally:
        core.close()


def test_from_pretrained_preserves_supplied_empty_scheduler(tiny_dense_runner, monkeypatch):
    worker = SingleGPUWorker(make_runtime(tiny_dense_runner))
    monkeypatch.setattr(SingleGPUWorker, "from_engine_args", lambda args: worker)
    scheduler = Scheduler(policy=PriorityPolicy())
    engine = Engine.from_pretrained(EngineArgs(model="local"), scheduler=scheduler)
    try:
        assert not len(scheduler)
        assert engine.scheduler is scheduler
        assert isinstance(engine.core.scheduler.policy, PriorityPolicy)
    finally:
        engine.close()


def test_fractional_token_count_is_rejected_before_kv_admission(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner)
    runtime.add_request([1, 2, 3], max_new_tokens=4)
    snapshot = runtime.scheduling_snapshot()
    plan = Scheduler().schedule(snapshot)
    batch = plan.batches[0]
    bad_item = replace(batch.requests[0], num_tokens=1.5)
    plan = replace(plan, batches=(replace(batch, requests=(bad_item,)),))
    try:
        with pytest.raises(PlanValidationError, match="must be integers"):
            runtime.execute(plan)
        assert runtime.scheduling_snapshot() == snapshot
        assert runtime.pool.manager.free_blocks == 32
    finally:
        runtime.close()


@pytest.mark.parametrize("priority", [1.5, "high", None])
def test_invalid_priority_is_rejected_at_submission(tiny_dense_runner, priority):
    with pytest.raises(TypeError, match="priority must be an integer"):
        Request("one", "hello", priority=priority)
    runtime = make_runtime(tiny_dense_runner)
    try:
        with pytest.raises(TypeError, match="priority must be an integer"):
            runtime.add_request([1, 2, 3], priority=priority)
        assert not runtime.requests
    finally:
        runtime.close()
