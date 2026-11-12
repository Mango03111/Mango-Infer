"""Prefix reuse through scheduling plans and the public Engine."""

from dataclasses import replace

import pytest
import torch

from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.control import RequestStatus, Scheduler
from mango.control.validation import PlanValidationError
from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker


def make_engine(runner, backend, **changes):
    config = RuntimeConfig(
        **(
            {
                "context_length": 64,
                "block_size": 2,
                "num_blocks": 32,
                "max_batch_size": 4,
                "token_budget": 8,
                "prefix_backend": backend,
            }
            | changes
        )
    )
    runtime = SingleGPURuntime(runner, config)
    runtime.eos = set()
    worker = SingleGPUWorker(runtime)
    return Engine(EngineArgs(model="local"), core=EngineCore(worker))


def run(engine, ids, output=3):
    name = engine.submit_tokens(ids, max_new_tokens=output)
    engine.wait(name)
    return engine.output(name).token_ids


@pytest.mark.parametrize("backend", ["none", "hash", "radix"])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 7, 8, 9])
def test_exact_output_and_expected_hits_at_prompt_boundaries(tiny_dense_runner, backend, length):
    engine = make_engine(tiny_dense_runner, backend)
    ids = list(range(1, length + 1))
    expected = tiny_dense_runner.generate(torch.tensor([ids]), max_new_tokens=3)
    try:
        assert run(engine, ids) == expected
        before = engine.metrics
        assert run(engine, ids) == expected
        hit = (length - 1) // 2 * 2 if backend != "none" else 0
        assert engine.metrics["prefix_hit_tokens"] - before["prefix_hit_tokens"] == hit
        assert engine.metrics["prefill_tokens"] - before["prefill_tokens"] == length - hit
        assert engine.metrics["saved_prefill_tokens"] == hit
        assert engine.metrics["prefix_queries"] == 2
        assert engine.metrics["prefix_hit_ratio"] == hit / (2 * length)
        assert engine.metrics["kv_reserved_blocks"] == 0
        engine.core.executor.runtime.clear_prefix_cache()
        assert engine.metrics["kv_free_blocks"] == 32
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_multiple_live_consumers_and_fork_reuse_same_physical_prefix(tiny_dense_runner, backend):
    engine = make_engine(tiny_dense_runner, backend)
    runtime = engine.core.executor.runtime
    prefix = [1, 2, 3, 4]
    try:
        run(engine, prefix + [5, 6])
        one = engine.submit_tokens(prefix + [7, 8], max_new_tokens=6)
        two = engine.submit_tokens(prefix + [9, 10], max_new_tokens=6)
        engine.step()
        tables = [runtime.pool.table(name) for name in (one, two)]
        assert tables[0][:2] == tables[1][:2]
        assert tables[0][2] != tables[1][2]
        assert all(runtime.pool.manager.get(bid).ref_count == 2 for bid in tables[0][:2])
        engine.cancel(one)
        assert all(runtime.pool.manager.get(bid).ref_count == 1 for bid in tables[1][:2])
        engine.wait(two)
        assert engine.output(two).token_ids == tiny_dense_runner.generate(
            torch.tensor([prefix + [9, 10]]), max_new_tokens=6
        )
        assert engine.get_request(one).status == RequestStatus.CANCELLED
        assert not runtime.requests and engine.metrics["kv_reserved_blocks"] == 0
    finally:
        engine.close()
    assert runtime.pool.manager.free_blocks == 32


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_chunked_prefill_publishes_only_computed_full_blocks(tiny_dense_runner, backend):
    engine = make_engine(tiny_dense_runner, backend, token_budget=1)
    runtime = engine.core.executor.runtime
    try:
        name = engine.submit_tokens([1, 2, 3, 4, 5], max_new_tokens=4)
        engine.step()
        assert not runtime.pool.prefix.match((1, 2, 3, 4, 5))
        engine.step()
        assert len(runtime.pool.prefix.match((1, 2, 3, 4, 5))) == 1
        other = engine.submit_tokens([1, 2, 3, 9], max_new_tokens=2)
        engine.step()
        assert runtime.requests[other].prefix_hit_tokens == 2
        engine.cancel(name)
        engine.wait(other)
        assert engine.output(other).token_ids == tiny_dense_runner.generate(
            torch.tensor([[1, 2, 3, 9]]), max_new_tokens=2
        )
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_eviction_pressure_is_bounded_and_old_prefixes_do_not_hit(tiny_dense_runner, backend):
    engine = make_engine(tiny_dense_runner, backend, num_blocks=4)
    runtime = engine.core.executor.runtime
    try:
        for index in range(100):
            ids = [index % 50 + 1, 2, 3, 4, 5, 6]
            assert run(engine, ids, output=2) == tiny_dense_runner.generate(
                torch.tensor([ids]), max_new_tokens=2
            )
            assert engine.metrics["prefix_cached_blocks"] <= 4
            assert engine.metrics["kv_free_blocks"] + engine.metrics["prefix_evictable_blocks"] == 4
            assert not runtime.requests and engine.metrics["kv_reserved_blocks"] == 0
            assert all(b.ref_count == 0 for b in runtime.pool.manager._blocks.values())
        assert engine.metrics["prefix_evictions"] > 0
        assert not runtime.pool.prefix.match((51, 2, 3, 4, 5, 6))
        runtime.clear_prefix_cache()
        assert engine.metrics["kv_free_blocks"] == 4
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_clear_invalidates_a_saved_plan_and_retains_active_kv(tiny_dense_runner, backend):
    engine = make_engine(tiny_dense_runner, backend)
    runtime = engine.core.executor.runtime
    try:
        run(engine, [1, 2, 3, 4, 5])
        runtime.add_request([1, 2, 3, 4, 5], max_new_tokens=4, request_id="direct")
        state = runtime.scheduling_snapshot()
        plan = Scheduler().schedule(state)
        assert plan.admissions[0].cached_tokens == 4
        assert plan.admissions[0].prefix_blocks == state.waiting[0].prefix_blocks
        runtime.clear_prefix_cache()
        before = runtime.scheduling_snapshot()
        with pytest.raises(PlanValidationError, match="stale snapshot"):
            runtime.execute(plan)
        assert runtime.scheduling_snapshot() == before
        runtime.run()
        assert runtime.pool.manager.free_blocks + len(runtime.pool.manager.evictable_blocks) == 32
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["hash", "radix"])
@pytest.mark.parametrize("failure", ["prefill", "decode"])
def test_failed_request_does_not_poison_shared_prefix(
    tiny_dense_runner, backend, failure, monkeypatch
):
    engine = make_engine(tiny_dense_runner, backend)
    runtime = engine.core.executor.runtime
    ids = [1, 2, 3, 4, 5]
    try:
        expected = run(engine, ids)
        name = engine.submit_tokens(ids, max_new_tokens=4)
        if failure == "decode":
            engine.step()
        original = runtime.model.forward

        def fail(*args, **kwargs):
            raise RuntimeError("prefix model failure")

        monkeypatch.setattr(runtime.model, "forward", fail)
        with pytest.raises(RuntimeError, match="prefix model failure"):
            engine.step()
        assert engine.get_request(name).status == RequestStatus.FAILED
        assert not runtime.requests
        assert engine.metrics["kv_free_blocks"] + engine.metrics["prefix_evictable_blocks"] == 32
        monkeypatch.setattr(runtime.model, "forward", original)
        assert run(engine, ids) == expected
        assert runtime.pool.prefix.match(tuple(ids))
    finally:
        engine.close()


def test_plan_cannot_forge_a_prefix_hit(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner, "hash")
    runtime = engine.core.executor.runtime
    try:
        run(engine, [1, 2, 3, 4, 5])
        runtime.add_request([1, 2, 3, 4, 5], request_id="direct", max_new_tokens=2)
        state = runtime.scheduling_snapshot()
        plan = Scheduler().schedule(state)
        admission = replace(plan.admissions[0], cached_tokens=2)
        with pytest.raises(PlanValidationError, match="prefix admission"):
            runtime.execute(replace(plan, admissions=(admission,)))
        assert runtime.scheduling_snapshot() == state
    finally:
        engine.close()


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_metrics_count_actual_admissions_and_public_cache_clear(tiny_dense_runner, backend):
    engine = make_engine(tiny_dense_runner, backend)
    runtime = engine.core.executor.runtime
    ids = [1, 2, 3, 4, 5]
    try:
        run(engine, ids)
        name = engine.submit_tokens(ids, max_new_tokens=4)
        engine.core._dispatch_waiting()
        for _ in range(10):
            state = runtime.scheduling_snapshot()
            assert engine.scheduler.schedule(state).admissions[0].cached_tokens == 4
        assert engine.metrics["prefix_queries"] == 1
        engine.step()
        assert engine.scheduler.prefix_metrics["prefix_hit_tokens"] == 4
        assert engine.scheduler.prefix_metrics["prefix_query_tokens"] == 10
        assert engine.scheduler.prefix_metrics["prefix_hit_ratio"] == 0.4
        engine.clear_prefix_cache()
        assert not runtime.pool.prefix.match(tuple(ids))
        assert runtime.pool.manager.free_blocks < 32  # Live KV is preserved.
        engine.wait(name)
        engine.clear_prefix_cache()
        assert engine.metrics["kv_free_blocks"] == 32
        run(engine, ids)
        assert engine.metrics["prefix_hit_tokens"] == 4  # No phantom hit after clear.
    finally:
        engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.clear_prefix_cache()


@pytest.mark.parametrize("field", ["reserved_blocks", "cached_tokens"])
def test_fractional_admission_metadata_is_rejected_before_page_acquisition(
    tiny_dense_runner, field
):
    engine = make_engine(tiny_dense_runner, "hash")
    runtime = engine.core.executor.runtime
    try:
        run(engine, [1, 2, 3, 4, 5])
        runtime.add_request([1, 2, 3, 4, 5], request_id="direct", max_new_tokens=2)
        state = runtime.scheduling_snapshot()
        plan = Scheduler().schedule(state)
        admission = plan.admissions[0]
        malformed = replace(admission, **{field: float(getattr(admission, field))})
        with pytest.raises(PlanValidationError, match="must be integers"):
            runtime.execute(replace(plan, admissions=(malformed,)))
        assert runtime.scheduling_snapshot() == state
    finally:
        engine.close()
