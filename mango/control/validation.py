"""Execution safety checks independent of the selected scheduling policy."""

from __future__ import annotations

from mango.control.plan import SchedulePlan, SchedulingSnapshot


class PlanValidationError(ValueError):
    """A plan is stale or violates the execution snapshot's resource limits."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PlanValidationError(f"invalid schedule plan: {message}")


def validate_plan(plan: SchedulePlan, state: SchedulingSnapshot) -> None:
    """Reject unsafe plans before page allocation or model execution.

    Policy may choose order, smaller chunks or a smaller budget. Validation only
    enforces resource, dependency and asynchronous-lifetime constraints.
    """
    limits = state.limits
    _require(plan.runtime_id == state.runtime_id, "different runtime")
    _require(plan.version == state.version, "stale snapshot version")
    _require(isinstance(plan.token_budget, int), "token budget must be an integer")
    _require(0 < plan.token_budget <= limits.token_budget, "token budget out of range")
    _require(plan.num_scheduled_tokens <= plan.token_budget, "token budget exceeded")
    _require(plan.resolve_pending == bool(state.pending_ids), "pending Decode must be resolved")
    active = {r.request_id: r for r in state.active}
    original_active = dict(active)
    terminated = set()
    for terminal in plan.terminations:
        _require(terminal.request_id not in terminated, "duplicate termination")
        request = next(
            (r for r in state.active + state.waiting if r.request_id == terminal.request_id), None
        )
        _require(request is not None, "unknown termination")
        _require(terminal.reason in {"timeout", "rejected"}, "invalid terminal reason")
        if terminal.reason == "timeout":
            _require(bool(request.expired_reason), "request has not expired")
        else:
            _require(
                limits.kv_policy == "dynamic"
                and limits.capacity_action == "reject"
                and request in state.waiting,
                "rejection is disabled or request is active",
            )
        terminated.add(terminal.request_id)
        active.pop(terminal.request_id, None)
    _require(len(set(plan.preemptions)) == len(plan.preemptions), "duplicate preemption")
    for name in plan.preemptions:
        _require(
            limits.kv_policy == "dynamic" and limits.capacity_action == "preempt",
            "preemption is disabled",
        )
        _require(name in active and name not in terminated, "unknown preemption")
        active.pop(name)
    _require(
        not state.pending_ids
        or (
            not plan.preemptions
            and not plan.batches
            and all(t.reason == "timeout" for t in plan.terminations)
        )
        or (not plan.preemptions and not plan.terminations),
        "pending Decode must resolve before terminal release",
    )
    waiting = {r.request_id: r for r in state.waiting}
    admitted = set()
    reserved = state.reserved_blocks
    pinned_cold_pages = set()
    for admission in plan.admissions:
        name = admission.request_id
        _require(
            name in waiting and name not in admitted and name not in terminated,
            "unknown or duplicate admission",
        )
        request = waiting[name]
        _require(
            isinstance(admission.reserved_blocks, int)
            and isinstance(admission.cached_tokens, int)
            and all(
                isinstance(bid, int) and isinstance(version, int)
                for bid, version in admission.prefix_blocks
            ),
            "prefix admission sizes and references must be integers",
        )
        _require(
            admission.reserved_blocks
            == (request.reservation(limits.block_size) if limits.kv_policy == "reserved" else 0),
            "incorrect reservation size",
        )
        _require(
            admission.cached_tokens == request.cached_tokens
            and admission.prefix_blocks == request.prefix_blocks,
            "stale or incorrect prefix admission",
        )
        _require(
            admission.cached_tokens == len(admission.prefix_blocks) * limits.block_size,
            "prefix admission must contain complete pages",
        )
        pinned_cold_pages.update(
            bid for bid, _ in admission.prefix_blocks if bid in state.evictable_blocks
        )
        reserved += admission.reserved_blocks
        admitted.add(name)
        active[name] = request
    _require(len(active) <= limits.max_batch_size, "batch capacity exceeded")
    _require(
        limits.kv_policy != "reserved" or reserved <= limits.num_blocks,
        "KV reservation capacity exceeded",
    )

    selected = set()
    new_blocks = 0
    for batch in plan.batches:
        _require(batch.phase in {"prefill", "decode"}, "unknown execution phase")
        _require(0 < len(batch.requests) <= limits.max_batch_size, "invalid batch size")
        for item in batch.requests:
            _require(item.request_id in active, "request was not admitted")
            _require(item.request_id not in selected, "request scheduled more than once")
            selected.add(item.request_id)
            request = active[item.request_id]
            _require(item.cached_tokens == request.cached_tokens, "stale request position")
            _require(item.priority == request.priority, "stale request priority")
            _require(
                all(
                    isinstance(value, int)
                    for value in (item.cached_tokens, item.num_tokens, item.new_blocks)
                ),
                "token positions, counts and page demand must be integers",
            )
            _require(item.num_tokens > 0, "token count must be positive")
            end = item.cached_tokens + item.num_tokens
            _require(end <= limits.context_length, "context length exceeded")
            if batch.phase == "prefill":
                _require(
                    item.num_tokens == request.prefill_count(item.num_tokens),
                    "Prefill crosses a requested checkpoint",
                )
                _require(
                    request.cached_tokens < request.prompt_tokens,
                    "Prefill selected for a Decode request",
                )
                _require(
                    end <= (request.original_prompt_tokens or request.prompt_tokens),
                    "Prefill exceeds prompt boundary; replay history through Decode",
                )
            else:
                _require(item.num_tokens == 1, "Decode requires exactly one token")
                _require(
                    request.cached_tokens >= request.prompt_tokens
                    or (
                        request.original_prompt_tokens > 0
                        and request.cached_tokens >= request.original_prompt_tokens
                        and request.generated_tokens > 0
                    ),
                    "Decode selected before Prefill completion",
                )
                _require(
                    0 < request.generated_tokens < request.max_new_tokens,
                    "Decode output length exceeded or no input token",
                )
            expected_blocks = max(
                0, (end + limits.block_size - 1) // limits.block_size - request.allocated_blocks
            )
            _require(item.new_blocks == expected_blocks, "incorrect physical page demand")
            _require(
                (end + limits.block_size - 1) // limits.block_size
                <= request.reservation(limits.block_size),
                "reserved pages exceeded",
            )
            new_blocks += item.new_blocks
    released = {
        bid for name, r in original_active.items() if name not in active for bid in r.block_ids
    }
    held = {bid for r in active.values() for bid in r.block_ids}
    # Cold pages are already included in free_blocks. Pages newly unreferenced
    # by preemption/expiry become available exactly once, even when shared.
    freed = len(released - held - set(state.evictable_blocks))
    _require(
        new_blocks + len(pinned_cold_pages) <= state.free_blocks + freed,
        "physical KV capacity exceeded",
    )
    _require(not (set(plan.preemptions) & selected), "preempted request was scheduled")

    if plan.resolve_pending:
        _require(not plan.admissions, "cannot admit requests before pending work is resolved")
        if plan.batches:
            _require(plan.async_decode, "lookahead requires asynchronous execution")
            _require(not state.waiting, "lookahead cannot bypass waiting work")
            _require(
                state.pending_ids == tuple(r.request_id for r in state.active),
                "lookahead membership changed",
            )
            _require(
                len(plan.batches) == 1 and plan.batches[0].phase == "decode",
                "lookahead requires one Decode batch",
            )
            _require(
                tuple(i.request_id for i in plan.batches[0].requests) == state.pending_ids,
                "lookahead order differs from pending tokens",
            )
            _require(
                all(r.generated_tokens + 2 <= r.max_new_tokens for r in state.active),
                "lookahead exceeds output length",
            )
    if plan.async_decode:
        _require(state.async_decode, "asynchronous execution is disabled")
        _require(
            len(plan.batches) == 1 and plan.batches[0].phase == "decode",
            "asynchronous execution requires one Decode batch",
        )
        _require(
            selected == set(active) and len(admitted) == len(state.waiting),
            "asynchronous execution requires stable membership",
        )
        _require(
            all(r.cached_tokens >= r.prompt_tokens for r in active.values()),
            "asynchronous replay cannot consume predicted historical tokens",
        )
        _require(
            all(r.temperature == 0 for r in active.values()),
            "asynchronous execution requires greedy sampling",
        )
    if not plan.has_work:
        _require(
            not state.active and not state.waiting, f"no progress; blocked requests: {plan.blocked}"
        )
