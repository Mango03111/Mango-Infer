"""CPU scheduling contracts, independent of model execution."""

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from mango.control import (
    Admission,
    ExecutionBatch,
    FIFOPolicy,
    PriorityPolicy,
    RequestState,
    RequestStep,
    Scheduler,
    SchedulingLimits,
    SchedulingSnapshot,
)
from mango.control.validation import PlanValidationError, validate_plan


def snapshot(**changes):
    state = SchedulingSnapshot(
        "runtime",
        3,
        SchedulingLimits(64, 4, 16, 4, 8),
        free_blocks=16,
    )
    return replace(state, **changes)


def test_control_import_does_not_load_torch():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import mango.control; import sys; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_plan_is_immutable_deterministic_and_serializable():
    state = snapshot(waiting=(RequestState("one", 12, 4, priority=3),))
    scheduler = Scheduler()
    plan = scheduler.schedule(state)
    assert plan == scheduler.schedule(state)
    assert state.waiting[0].cached_tokens == 0
    assert plan.admissions == (Admission("one", 4),)
    assert plan.batches == (ExecutionBatch("prefill", (RequestStep("one", 0, 8, 2, 3),)),)
    assert plan.num_scheduled_tokens == 8
    assert json.loads(json.dumps(asdict(plan)))["version"] == 3
    with pytest.raises(FrozenInstanceError):
        plan.token_budget = 16
    validate_plan(plan, state)


def test_mixed_plan_decode_first_then_chunked_prefill_crosses_page():
    state = snapshot(
        active=(RequestState("decode", 4, 10, 7, 4, 2), RequestState("prefill", 12, 2, 3, 0, 1)),
        reserved_blocks=8,
        free_blocks=13,
    )
    plan = FIFOPolicy().schedule(state)
    assert [
        (b.phase, [(i.request_id, i.num_tokens, i.new_blocks) for i in b.requests])
        for b in plan.batches
    ] == [
        ("decode", [("decode", 1, 0)]),
        ("prefill", [("prefill", 7, 2)]),
    ]
    assert plan.num_scheduled_tokens == 8
    validate_plan(plan, state)


@pytest.mark.parametrize(
    "reason,limits,reserved",
    [
        ("kv_capacity", SchedulingLimits(64, 4, 4, 4, 8), 3),
        ("batch_capacity", SchedulingLimits(64, 4, 16, 1, 8), 3),
    ],
)
def test_blocked_admission_preserves_existing_work(reason, limits, reserved):
    state = snapshot(
        limits=limits,
        active=(RequestState("old", 4, 8, 4, 1, 1),),
        waiting=(RequestState("new", 4, 4),),
        reserved_blocks=reserved,
    )
    plan = FIFOPolicy().schedule(state)
    assert not plan.admissions
    assert [(b.request_id, b.reason) for b in plan.blocked] == [("new", reason)]
    assert plan.batches[0].requests[0].request_id == "old"
    validate_plan(plan, state)


def test_priority_policy_changes_admission_without_device_code():
    state = snapshot(
        limits=SchedulingLimits(64, 4, 16, 2, 8),
        waiting=(
            RequestState("first", 4, 4),
            RequestState("high", 4, 4, priority=10),
            RequestState("equal", 4, 4, priority=10),
        ),
    )
    fifo = Scheduler().schedule(state)
    priority = Scheduler(policy=PriorityPolicy()).schedule(state)
    assert [a.request_id for a in fifo.admissions] == ["first", "high"]
    assert [a.request_id for a in priority.admissions] == ["high", "equal"]
    validate_plan(priority, state)


def test_insufficient_token_budget_records_omitted_requests():
    state = snapshot(
        limits=SchedulingLimits(64, 4, 16, 4, 1),
        waiting=(RequestState("one", 4, 4), RequestState("two", 4, 4)),
    )
    plan = FIFOPolicy().schedule(state)
    assert plan.num_scheduled_tokens == 1
    assert [(b.request_id, b.reason) for b in plan.blocked] == [("two", "token_budget")]
    validate_plan(plan, state)


@pytest.mark.parametrize(
    "change",
    [
        {"waiting": (RequestState("new", 4, 4),)},
        {"pending_ids": ("other",)},
        {"async_decode": False},
        {"active": (RequestState("one", 4, 4, 5, 3, 2),)},
    ],
)
def test_pending_decode_drains_on_unstable_membership_or_length(change):
    state = snapshot(
        active=(RequestState("one", 4, 8, 5, 1, 2),),
        reserved_blocks=3,
        pending_ids=("one",),
        async_decode=True,
    )
    state = replace(state, **change)
    plan = FIFOPolicy().schedule(state)
    assert plan.resolve_pending and not plan.batches and not plan.async_decode
    validate_plan(plan, state)


def test_pending_decode_plans_lookahead_only_for_stable_greedy_batch():
    state = snapshot(
        active=(RequestState("one", 4, 8, 5, 1, 2),),
        reserved_blocks=3,
        pending_ids=("one",),
        async_decode=True,
    )
    plan = FIFOPolicy().schedule(state)
    assert plan.resolve_pending and plan.async_decode
    assert plan.batches[0].requests == (RequestStep("one", 5, 1, 0),)
    validate_plan(plan, state)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"runtime_id": "another"}, "different runtime"),
        ({"version": 2}, "stale snapshot"),
        ({"token_budget": 1}, "budget exceeded"),
        ({"admissions": (Admission("missing", 2),)}, "unknown or duplicate admission"),
        ({"admissions": (Admission("one", 1),)}, "reservation size"),
        (
            {"batches": (ExecutionBatch("decode", (RequestStep("one", 0, 1, 1),)),)},
            "before Prefill",
        ),
        (
            {"batches": (ExecutionBatch("prefill", (RequestStep("one", 0, 4, 0),)),)},
            "physical page demand",
        ),
        (
            {"batches": (ExecutionBatch("prefill", (RequestStep("one", 1, 4, 1),)),)},
            "stale request position",
        ),
        (
            {"batches": (ExecutionBatch("prefill", (RequestStep("one", 0, 5, 2),)),)},
            "exceeds prompt",
        ),
        ({"async_decode": True}, "asynchronous execution is disabled"),
        ({"resolve_pending": True}, "pending Decode"),
        ({"batches": ()}, "no progress"),
    ],
)
def test_unsafe_plans_fail_before_execution(change, message):
    state = snapshot(waiting=(RequestState("one", 4, 4),))
    plan = FIFOPolicy().schedule(state)
    with pytest.raises(PlanValidationError, match=message):
        validate_plan(replace(plan, **change), state)


def test_kv_shortage_cannot_silently_spin_on_empty_plan():
    state = snapshot(
        limits=SchedulingLimits(64, 4, 1, 4, 8), waiting=(RequestState("oversized", 4, 4),)
    )
    plan = FIFOPolicy().schedule(state)
    assert plan.blocked[0].reason == "kv_capacity"
    with pytest.raises(PlanValidationError, match="no progress.*kv_capacity"):
        validate_plan(plan, state)
    empty = snapshot()
    validate_plan(FIFOPolicy().schedule(empty), empty)


def test_custom_smaller_chunks_are_valid_but_duplicate_work_is_rejected():
    state = snapshot(waiting=(RequestState("one", 4, 4),))
    plan = FIFOPolicy().schedule(state)
    batch = ExecutionBatch("prefill", (RequestStep("one", 0, 2, 1),))
    validate_plan(replace(plan, token_budget=2, batches=(batch,)), state)
    with pytest.raises(PlanValidationError, match="more than once"):
        validate_plan(replace(plan, batches=(batch, batch)), state)


def test_plan_cannot_schedule_unadmitted_request_or_exceed_free_pages():
    state = snapshot(waiting=(RequestState("one", 4, 4),))
    plan = FIFOPolicy().schedule(state)
    with pytest.raises(PlanValidationError, match="not admitted"):
        validate_plan(replace(plan, admissions=()), state)
    with pytest.raises(PlanValidationError, match="physical KV capacity"):
        validate_plan(plan, replace(state, free_blocks=0))
