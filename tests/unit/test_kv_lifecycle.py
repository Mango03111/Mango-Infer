"""Capacity pressure must preserve output and reclaim every request reference."""

import time
from dataclasses import replace

import pytest
import torch

from mango.control import RequestStatus, Scheduler
from mango.control.validation import PlanValidationError
from tests.unit.test_prefix_runtime import make_engine, run


def finish(engine, limit=500):
    for _ in range(limit):
        if not engine.core.has_unfinished:
            return
        engine.step()
    pytest.fail("scheduler made no bounded progress")


@pytest.mark.parametrize("backend", ["none", "hash", "radix"])
def test_pressure_recompute_matches_uninterrupted_and_has_bounded_progress(
    tiny_dense_runner, backend
):
    engine = make_engine(
        tiny_dense_runner,
        backend,
        num_blocks=6,
        max_batch_size=4,
        token_budget=4,
        kv_policy="dynamic",
    )
    runtime = engine.core.executor.runtime
    prompts = [[1, 2, 3, 4, 5], [9, 8, 7, 6], [5, 6, 7, 8]]
    expected = [
        tiny_dense_runner.generate(torch.tensor([ids]), max_new_tokens=6) for ids in prompts
    ]
    try:
        names = [engine.submit_tokens(ids, max_new_tokens=6) for ids in prompts]
        finish(engine)
        assert [engine.output(name).token_ids for name in names] == expected
        assert engine.metrics["preemptions"] > 0
        assert engine.metrics["resumed_requests"] > 0
        assert engine.metrics["recomputed_tokens"] > 0
        assert engine.metrics["kv_high_water_blocks"] <= 6
        assert engine.metrics["kv_reserved_blocks"] == 0
        assert engine.metrics["kv_free_blocks"] + engine.metrics["prefix_evictable_blocks"] == 6
        assert engine.metrics["completed_requests"] == 3
        assert not runtime.requests
    finally:
        engine.close()
    assert runtime.pool.manager.free_blocks == 6


@pytest.mark.parametrize("backend", ["none", "hash", "radix"])
def test_higher_priority_arrival_preempts_and_preserves_already_emitted_tokens(
    tiny_dense_runner, backend
):
    engine = make_engine(
        tiny_dense_runner,
        backend,
        num_blocks=6,
        max_batch_size=1,
        kv_policy="dynamic",
        token_budget=8,
    )
    try:
        low = engine.submit_tokens([1, 2, 3], max_new_tokens=7)
        engine.step()
        prefix = engine.output(low).token_ids
        high = engine.submit_tokens([7, 8, 9], max_new_tokens=2, priority=10)
        engine.step()
        assert engine.metrics["preemptions"] == 1
        assert engine.output(low).token_ids == prefix
        engine.wait(high)
        assert not engine.get_request(low).is_finished
        finish(engine)
        assert engine.output(low).token_ids == tiny_dense_runner.generate(
            torch.tensor([[1, 2, 3]]), max_new_tokens=7
        )
        assert engine.output(high).token_ids == tiny_dense_runner.generate(
            torch.tensor([[7, 8, 9]]), max_new_tokens=2
        )
        assert engine.metrics["completed_requests"] == 2
    finally:
        engine.close()


@pytest.mark.parametrize("action", ["queue", "reject"])
def test_capacity_action_queues_or_rejects_without_preempting(tiny_dense_runner, action):
    engine = make_engine(
        tiny_dense_runner, "none", num_blocks=4, kv_policy="dynamic", capacity_action=action
    )
    try:
        one = engine.submit_tokens([1, 2, 3], max_new_tokens=4)
        two = engine.submit_tokens([4, 5, 6], max_new_tokens=4)
        engine.step()
        finish(engine)
        assert engine.get_request(one).status == RequestStatus.FINISHED
        assert engine.get_request(two).status == (
            RequestStatus.REJECTED if action == "reject" else RequestStatus.FINISHED
        )
        assert engine.metrics["preemptions"] == 0
        assert engine.metrics["rejected_requests"] == int(action == "reject")
        assert engine.metrics["kv_free_blocks"] == 4
    finally:
        engine.close()


@pytest.mark.parametrize("active", [False, True])
def test_deadline_expiry_is_terminal_once_and_releases_pages(tiny_dense_runner, active):
    engine = make_engine(tiny_dense_runner, "hash", kv_policy="dynamic")
    try:
        name = engine.submit_tokens(
            [1, 2, 3, 4, 5], max_new_tokens=5, deadline=time.perf_counter() + 60
        )
        if active:
            engine.step()
        engine.core._dispatch_waiting()
        req = engine.core.executor.runtime.requests[name]
        req.deadline = time.perf_counter() - 1
        engine.step()
        assert engine.get_request(name).status == RequestStatus.TIMED_OUT
        assert engine.metrics["timed_out_requests"] == 1
        assert engine.metrics["failed_requests"] == 0
        engine.step()
        assert engine.metrics["timed_out_requests"] == 1
        assert engine.metrics["kv_reserved_blocks"] == 0
        engine.clear_prefix_cache()
        assert engine.metrics["kv_free_blocks"] == 32
        assert engine.get_request(name).error
    finally:
        engine.close()


def test_max_queue_wait_and_global_timeout_do_not_wait_for_admission(tiny_dense_runner):
    engine = make_engine(
        tiny_dense_runner, "none", kv_policy="dynamic", max_batch_size=1, request_timeout_seconds=60
    )
    try:
        one = engine.submit_tokens([1, 2, 3], max_new_tokens=6)
        engine.step()
        two = engine.submit_tokens([4, 5, 6], max_new_tokens=6, max_wait_seconds=0.1)
        engine.core._dispatch_waiting()
        runtime = engine.core.executor.runtime
        runtime.requests[two].queued_at -= 1
        engine.step()
        assert engine.get_request(two).status == RequestStatus.TIMED_OUT
        assert not engine.get_request(one).is_finished
        assert engine.metrics["max_queue_wait_seconds"] >= 1
        assert runtime.requests[one].deadline is not None
        finish(engine)
    finally:
        engine.close()


def test_forged_preemption_rejected_without_side_effects(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner, "none", kv_policy="dynamic")
    runtime = engine.core.executor.runtime
    try:
        runtime.add_request([1, 2, 3], max_new_tokens=4)
        plan = Scheduler().schedule(runtime.scheduling_snapshot())
        before = runtime.scheduling_snapshot()
        for names in [("unknown",), ("unknown", "unknown")]:
            with pytest.raises(PlanValidationError, match="preemption"):
                runtime.execute(replace(plan, preemptions=names))
            assert runtime.scheduling_snapshot() == before
        runtime.run()
    finally:
        engine.close()


def test_dynamic_shared_prefix_admits_more_than_worst_case_reservation(tiny_dense_runner):
    engine = make_engine(
        tiny_dense_runner, "hash", kv_policy="dynamic", num_blocks=6, max_batch_size=4
    )
    try:
        run(engine, [1, 2, 3, 4, 5], output=2)
        names = [engine.submit_tokens([1, 2, 3, 4, 5], max_new_tokens=2) for _ in range(4)]
        engine.step()
        assert engine.metrics["max_active"] == 4
        assert engine.metrics["kv_active_blocks"] == 6
        finish(engine)
        assert len({engine.output(name).token_ids for name in names}) == 1
        assert engine.metrics["preemptions"] == 0
        assert engine.metrics["kv_free_blocks"] + engine.metrics["prefix_evictable_blocks"] == 6
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["none", "hash", "radix"])
@pytest.mark.parametrize("budget", [1, 3, 8])
def test_repeated_pressure_and_cancellation_preserve_outputs(tiny_dense_runner, backend, budget):
    import random

    rng = random.Random(17)
    engine = make_engine(
        tiny_dense_runner,
        backend,
        num_blocks=5,
        max_batch_size=3,
        kv_policy="dynamic",
        token_budget=budget,
    )
    runtime = engine.core.executor.runtime
    try:
        for cycle in range(8):
            prompts = [[rng.randrange(1, 63) for _ in range(rng.randrange(1, 6))] for _ in range(3)]
            names = [
                engine.submit_tokens(ids, max_new_tokens=4, priority=rng.randrange(3))
                for ids in prompts
            ]
            engine.step()
            if cycle % 2:
                engine.cancel(names[1])
            finish(engine)
            for index, name in enumerate(names):
                if cycle % 2 and index == 1:
                    assert engine.get_request(name).status == RequestStatus.CANCELLED
                else:
                    assert engine.output(name).token_ids == tiny_dense_runner.generate(
                        torch.tensor([prompts[index]]), max_new_tokens=4
                    )
            assert engine.metrics["kv_reserved_blocks"] == 0
            assert runtime.pool.available_blocks == 5
        engine.clear_prefix_cache()
        assert runtime.pool.manager.free_blocks == 5
    finally:
        engine.close()


def test_preempted_request_failure_and_close_release_all_pages(tiny_dense_runner, monkeypatch):
    engine = make_engine(
        tiny_dense_runner, "hash", num_blocks=6, max_batch_size=1, kv_policy="dynamic"
    )
    runtime = engine.core.executor.runtime
    low = engine.submit_tokens([1, 2, 3], max_new_tokens=6)
    engine.step()
    high = engine.submit_tokens([8, 9, 10], max_new_tokens=4, priority=10)
    engine.step()
    assert runtime.requests[low] in runtime.waiting

    def fail(*args, **kwargs):
        raise RuntimeError("injected recompute failure")

    monkeypatch.setattr(runtime.model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        engine.step()
    assert all(engine.get_request(n).status == RequestStatus.FAILED for n in (low, high))
    assert runtime.pool.available_blocks == 6
    assert not runtime.requests
    engine.close()
    assert runtime.pool.manager.free_blocks == 6


def test_expired_plan_does_not_cancel_unexpired_and_replay_cannot_mutate(tiny_dense_runner):
    from mango.control.plan import Termination

    engine = make_engine(tiny_dense_runner, "none", kv_policy="dynamic")
    runtime = engine.core.executor.runtime
    try:
        req = runtime.add_request([1, 2, 3], max_new_tokens=5)
        state = runtime.scheduling_snapshot()
        plan = Scheduler().schedule(state)
        with pytest.raises(PlanValidationError, match="not expired"):
            runtime.execute(replace(plan, terminations=(Termination(req.request_id, "timeout"),)))
        assert runtime.scheduling_snapshot() == state
        runtime.execute(plan)
        with pytest.raises(PlanValidationError, match="stale"):
            runtime.execute(plan)
        runtime.run()
    finally:
        engine.close()


def test_unserviceable_request_is_rejected_without_failing_other_work(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner, "none", num_blocks=3, kv_policy="dynamic")
    try:
        large = engine.submit_tokens([1, 2, 3, 4, 5], max_new_tokens=5)
        small = engine.submit_tokens([1, 2], max_new_tokens=2)
        finish(engine)
        assert engine.get_request(large).status == RequestStatus.REJECTED
        assert "total KV page capacity" in engine.get_request(large).error
        assert engine.get_request(small).status == RequestStatus.FINISHED
        assert engine.metrics["rejected_requests"] == 1
        assert engine.metrics["failed_requests"] == 0
        assert engine.metrics["kv_free_blocks"] == 3
    finally:
        engine.close()


def test_preemption_budget_counts_only_pages_losing_the_last_reference():
    from mango.control import (
        Admission,
        ExecutionBatch,
        RequestState,
        RequestStep,
        SchedulePlan,
        SchedulingLimits,
        SchedulingSnapshot,
    )
    from mango.control.validation import validate_plan

    state = SchedulingSnapshot(
        "runtime",
        1,
        SchedulingLimits(16, 2, 3, 3, 6, "dynamic", "preempt"),
        active=(
            RequestState("a", 3, 2, 3, 1, 2, block_ids=(0, 1)),
            RequestState("b", 3, 2, 3, 1, 2, block_ids=(0, 2)),
        ),
        waiting=(RequestState("c", 3, 1),),
        free_blocks=0,
    )
    plan = SchedulePlan(
        "runtime",
        1,
        6,
        admissions=(Admission("c", 0),),
        preemptions=("b",),
        batches=(ExecutionBatch("prefill", (RequestStep("c", 0, 3, 2),)),),
    )
    with pytest.raises(PlanValidationError, match="physical KV capacity"):
        validate_plan(plan, state)
    # Only page 2 is released. Page 0 must remain held by request a.
    validate_plan(
        replace(plan, batches=(ExecutionBatch("prefill", (RequestStep("c", 0, 2, 1),)),)), state
    )


def test_equal_priority_waiting_arrivals_do_not_thrash_partial_prefills(tiny_dense_runner):
    engine = make_engine(
        tiny_dense_runner,
        "none",
        num_blocks=5,
        max_batch_size=4,
        kv_policy="dynamic",
        token_budget=4,
    )
    try:
        prompts = [[j + 1, 2, 3, 4, 5] for j in range(4)]
        names = [engine.submit_tokens(ids, max_new_tokens=2) for ids in prompts]
        finish(engine, limit=40)
        assert engine.metrics["preemptions"] == 0
        assert engine.metrics["recomputed_tokens"] == 0
        assert [engine.output(n).token_ids for n in names] == [
            tiny_dense_runner.generate(torch.tensor([ids]), max_new_tokens=2) for ids in prompts
        ]
    finally:
        engine.close()


def test_recovery_replays_multiple_outputs_through_single_token_decode(tiny_dense_runner):
    engine = make_engine(
        tiny_dense_runner,
        "none",
        kv_policy="dynamic",
        num_blocks=8,
        max_batch_size=1,
        token_budget=8,
    )
    runtime = engine.core.executor.runtime
    try:
        low = engine.submit_tokens([1, 2, 3], max_new_tokens=8)
        for _ in range(4):
            engine.step()
        retained = engine.output(low).token_ids
        assert len(retained) == 4
        high = engine.submit_tokens([4, 5, 6], max_new_tokens=2, priority=10)
        engine.wait(high)
        while runtime.requests[low] in runtime.waiting:
            engine.step()
        req = runtime.requests[low]
        assert req.cached_tokens == 3
        assert engine.output(low).token_ids == retained
        for _ in range(3):
            state = runtime.scheduling_snapshot()
            plan = engine.scheduler.schedule(state)
            assert len(plan.batches) == 1 and plan.batches[0].phase == "decode"
            assert plan.batches[0].requests[0].num_tokens == 1
            engine.step()
            assert engine.output(low).token_ids == retained
        finish(engine)
        assert engine.output(low).token_ids == tiny_dense_runner.generate(
            torch.tensor([[1, 2, 3]]), max_new_tokens=8
        )
    finally:
        engine.close()


def test_resume_prefix_reuse_is_separate_from_actual_recompute_work(tiny_dense_runner):
    engine = make_engine(
        tiny_dense_runner,
        "hash",
        kv_policy="dynamic",
        num_blocks=8,
        max_batch_size=1,
        token_budget=8,
    )
    try:
        low = engine.submit_tokens([1, 2, 3, 4, 5], max_new_tokens=4)
        engine.step()
        high = engine.submit_tokens([1, 2, 3, 4, 5], max_new_tokens=2, priority=10)
        finish(engine)
        m = engine.metrics
        assert m["preemptions"] == 1
        assert m["recompute_cache_hit_tokens"] == 4
        assert m["recomputed_tokens"] == 1
        assert (
            m["prefill_tokens"]
            + m["decode_tokens"]
            + m["saved_prefill_tokens"]
            - m["recomputed_tokens"]
            - m["recompute_cache_hit_tokens"]
        ) == 14
        assert all(engine.get_request(n).status == RequestStatus.FINISHED for n in (low, high))
    finally:
        engine.close()


def test_pending_final_token_does_not_override_an_expired_deadline(tiny_dense_runner):
    from types import SimpleNamespace

    engine = make_engine(tiny_dense_runner, "none", kv_policy="dynamic")
    runtime = engine.core.executor.runtime
    try:
        name = engine.submit_tokens([1, 2, 3], max_new_tokens=2)
        engine.step()
        req = runtime.requests[name]
        fenced = []
        runtime._pending = SimpleNamespace(
            requests=[req],
            cpu_ids=torch.tensor([9]),
            ready=SimpleNamespace(synchronize=lambda: fenced.append(True)),
        )
        req.deadline = time.perf_counter() - 1
        engine.step()
        assert fenced
        assert engine.get_request(name).status == RequestStatus.TIMED_OUT
        assert len(engine.output(name).token_ids) == 1
        assert engine.metrics["timed_out_requests"] == 1
        assert engine.metrics["completed_requests"] == 0
        assert runtime._pending is None
        assert runtime.pool.manager.free_blocks == 32
    finally:
        engine.close()
