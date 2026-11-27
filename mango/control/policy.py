"""CPU-only batch policy; no model, tokenizer or device imports are required."""

from __future__ import annotations

from typing import Protocol

from mango.control.plan import (
    Admission,
    BlockedRequest,
    ExecutionBatch,
    RequestState,
    RequestStep,
    SchedulePlan,
    SchedulingSnapshot,
    Termination,
)


class SchedulingPolicy(Protocol):
    def schedule(self, state: SchedulingSnapshot) -> SchedulePlan: ...


def _item(request: RequestState, count: int, block_size: int) -> RequestStep:
    end = request.cached_tokens + count
    return RequestStep(
        request.request_id,
        request.cached_tokens,
        count,
        max(0, (end + block_size - 1) // block_size - request.allocated_blocks),
        request.priority,
    )


class FIFOPolicy:
    """Reserve worst-case capacity, prioritize Decode, then chunk Prefill.

    Policy is stateless: equal immutable snapshots produce equal plans. Physical
    page ownership and GPU fences remain execution responsibilities.
    """

    def order_waiting(self, requests: tuple[RequestState, ...]) -> tuple[RequestState, ...]:
        return requests

    def schedule(self, state: SchedulingSnapshot) -> SchedulePlan:
        limits = state.limits
        expired = tuple(
            Termination(r.request_id, "timeout")
            for r in state.active + state.waiting
            if r.expired_reason
        )
        if expired and not state.pending_ids:
            return SchedulePlan(
                state.runtime_id, state.version, limits.token_budget, terminations=expired
            )
        if state.pending_ids:
            can_ahead = (
                state.async_decode
                and not expired
                and sum(_item(r, 1, limits.block_size).new_blocks for r in state.active)
                <= state.free_blocks
                and not state.waiting
                and state.pending_ids == tuple(r.request_id for r in state.active)
                and len(state.active) <= limits.token_budget
                and all(
                    r.temperature == 0 and r.generated_tokens + 2 <= r.max_new_tokens
                    for r in state.active
                )
            )
            batches = (
                (
                    ExecutionBatch(
                        "decode", tuple(_item(r, 1, limits.block_size) for r in state.active)
                    ),
                )
                if can_ahead
                else ()
            )
            return SchedulePlan(
                state.runtime_id,
                state.version,
                limits.token_budget,
                batches=batches,
                resolve_pending=True,
                async_decode=can_ahead,
                terminations=expired,
            )

        if limits.kv_policy == "dynamic":
            from mango.control.capacity_policy import dynamic_plan

            return dynamic_plan(self, state)
        active = list(state.active)
        reserved = state.reserved_blocks
        admissions = []
        blocked = []
        waiting = self.order_waiting(state.waiting)
        for index, request in enumerate(waiting):
            reason = (
                "batch_capacity"
                if len(active) >= limits.max_batch_size
                else "kv_capacity"
                if reserved + request.reservation(limits.block_size) > limits.num_blocks
                else None
            )
            if reason:
                blocked.extend(BlockedRequest(r.request_id, reason) for r in waiting[index:])
                break
            pages = request.reservation(limits.block_size)
            admissions.append(
                Admission(request.request_id, pages, request.cached_tokens, request.prefix_blocks)
            )
            reserved += pages
            active.append(request)

        budget = limits.token_budget
        decodes = [r for r in active if r.cached_tokens >= r.prompt_tokens][:budget]
        budget -= len(decodes)
        batches = []
        if decodes:
            batches.append(
                ExecutionBatch("decode", tuple(_item(r, 1, limits.block_size) for r in decodes))
            )
        prefills = []
        scheduled_ids = {r.request_id for r in decodes}
        for request in active:
            need = request.prompt_tokens - request.cached_tokens
            if need > 0 and budget > 0:
                count = request.prefill_count(min(need, budget))
                prefills.append(_item(request, count, limits.block_size))
                scheduled_ids.add(request.request_id)
                budget -= count
        if prefills:
            batches.append(ExecutionBatch("prefill", tuple(prefills)))
        blocked.extend(
            BlockedRequest(r.request_id, "token_budget")
            for r in active
            if r.request_id not in scheduled_ids
        )
        use_async = (
            state.async_decode
            and not blocked
            and bool(decodes)
            and decodes == active
            and all(r.temperature == 0 for r in active)
        )
        return SchedulePlan(
            state.runtime_id,
            state.version,
            limits.token_budget,
            admissions=tuple(admissions),
            batches=tuple(batches),
            blocked=tuple(blocked),
            async_decode=use_async,
        )


class PriorityPolicy(FIFOPolicy):
    """Higher numeric priority first among waiting work; equal priorities stay FIFO.

    Reserved mode keeps admitted reservations. Dynamic mode can preempt lower
    priority work when configured with capacity_action="preempt".
    """

    def order_waiting(self, requests: tuple[RequestState, ...]) -> tuple[RequestState, ...]:
        return tuple(sorted(requests, key=lambda request: -request.priority))
