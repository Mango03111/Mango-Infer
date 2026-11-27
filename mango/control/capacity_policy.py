"""Incremental KV allocation, bounded admission and recompute preemption."""

from mango.control.plan import Admission, BlockedRequest, ExecutionBatch, SchedulePlan, Termination


def physical_usage(active, admissions, steps):
    """Count unique held pages plus newly requested pages, including shared KV."""
    pages = {bid for request in active for bid in request.block_ids}
    pages.update(bid for request in admissions for bid, _ in request.prefix_blocks)
    return len(pages) + sum(step.new_blocks for step in steps)


def dynamic_plan(policy, state):
    from mango.control.policy import _item

    limits = state.limits
    active = list(state.active)
    waiting = list(policy.order_waiting(state.waiting))
    # Stable active-first ties avoid repeatedly preempting the same priority group.
    ranked = sorted(active + waiting, key=lambda r: -r.priority)
    admitted, victims, steps, phases, blocked, rejected = [], [], [], [], [], []
    selected = set()
    budget = limits.token_budget
    preempt = limits.capacity_action == "preempt"

    def usage(extra=None, item=None):
        return physical_usage(
            active,
            admitted + ([extra] if extra else []),
            steps + ([item] if item else []),
        )

    def victim_for(current):
        eligible = [
            r
            for r in active
            if r.request_id not in selected
            and r is not current
            and (
                r.priority < current.priority
                or (current not in waiting and r.priority == current.priority)
            )
        ]
        return min(eligible, key=lambda r: (r.priority, -active.index(r)), default=None)

    def remove(victim):
        active.remove(victim)
        victims.append(victim.request_id)

    def guaranteed(extra):
        requests = active + admitted + [extra]
        # Active list contains only existing requests, admissions are separate.
        pages = {bid for r in active for bid in r.block_ids}
        pages.update(bid for r in admitted + [extra] for bid, _ in r.prefix_blocks)
        return len(pages) + sum(
            r.reservation(limits.block_size) - r.allocated_blocks for r in requests
        )

    for request in ranked:
        name = request.request_id
        if name in victims:
            continue
        is_waiting = request in waiting
        if budget == 0:
            blocked.append(BlockedRequest(name, "token_budget"))
            continue
        if is_waiting and len(active) + len(admitted) >= limits.max_batch_size:
            victim = victim_for(request) if preempt else None
            # Equal priority waiting work cannot displace an already active batch.
            if victim is None or victim.priority >= request.priority:
                blocked.append(BlockedRequest(name, "batch_capacity"))
                if limits.capacity_action == "reject":
                    rejected.append(name)
                continue
            remove(victim)
        if is_waiting and not preempt and guaranteed(request) > limits.num_blocks:
            blocked.append(BlockedRequest(name, "kv_capacity"))
            if limits.capacity_action == "reject":
                rejected.append(name)
            continue
        need = request.prompt_tokens - request.cached_tokens
        original = request.original_prompt_tokens or request.prompt_tokens
        replay = original <= request.cached_tokens < request.prompt_tokens
        phase = "prefill" if need > 0 and not replay else "decode"
        count = (
            request.prefill_count(min(need, budget, original - request.cached_tokens))
            if phase == "prefill" else 1
        )
        extra = request if is_waiting else None
        # If there is room for one token, chunk to fit rather than evicting a peer.
        while usage(extra, _item(request, 1, limits.block_size)) > limits.num_blocks:
            victim = victim_for(request) if preempt else None
            if victim is None:
                break
            remove(victim)
        available = limits.num_blocks - usage(extra)
        capacity = (request.allocated_blocks + max(0, available)) * limits.block_size
        count = min(count, capacity - request.cached_tokens)
        if count <= 0 or usage(extra, _item(request, count, limits.block_size)) > limits.num_blocks:
            blocked.append(BlockedRequest(name, "kv_capacity"))
            if is_waiting and limits.capacity_action == "reject":
                rejected.append(name)
            continue
        if is_waiting:
            admitted.append(request)
        steps.append(_item(request, count, limits.block_size))
        phases.append(phase)
        selected.add(name)
        budget -= count

    batches = tuple(
        ExecutionBatch(phase, tuple(item for item, p in zip(steps, phases) if p == phase))
        for phase in ("decode", "prefill")
        if phase in phases
    )
    return SchedulePlan(
        state.runtime_id,
        state.version,
        limits.token_budget,
        admissions=tuple(
            Admission(r.request_id, 0, r.cached_tokens, r.prefix_blocks) for r in admitted
        ),
        batches=batches,
        blocked=tuple(blocked),
        preemptions=tuple(victims),
        terminations=tuple(Termination(name, "rejected") for name in rejected),
        # Dynamic batches can change at every boundary; resolve async tickets
        # before deciding whether pages need to be reclaimed.
        async_decode=(
            state.async_decode
            and len(batches) == 1
            and batches[0].phase == "decode"
            and not blocked
            and len(selected) == len(active) + len(admitted)
            and all(
                r.temperature == 0 and r.cached_tokens >= r.prompt_tokens for r in active + admitted
            )
        ),
    )
