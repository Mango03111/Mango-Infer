"""Real-device recompute, shared-page capacity and pending-ticket lifetimes."""

import os
import time

import pytest
import torch

from mango.compute.runtime import RuntimeConfig
from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker
from tests.integration.test_engine_integration_gpu import engine_and_runner as _base_fixture

engine_and_runner = _base_fixture

pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1", reason="set MANGO_GPU_TESTS=1 on a free CUDA device"
)

MODES = {
    "eager": {},
    "graph": {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
    "combined": {
        "attention_backend": "flash",
        "fast_ops": True,
        "cuda_graph": True,
        "compile_prefill": True,
        "async_decode": True,
    },
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("backend", ["none", "hash", "radix"])
def test_real_model_preemption_across_block_boundary(engine_and_runner, mode, backend):
    _, runner, _ = engine_and_runner
    runtime_config = RuntimeConfig(
        context_length=1024,
        num_blocks=5,
        max_batch_size=4,
        token_budget=1024,
        kv_policy="dynamic",
        prefix_backend=backend,
        **MODES[mode],
    )
    worker = SingleGPUWorker.from_runner(runner, runtime_config)
    worker.runtime.eos = set()
    engine = Engine(EngineArgs(model="local"), core=EngineCore(worker))
    prompts = [[(i * 17 + 11 + j * 997) % 32000 for i in range(256)] for j in range(4)]
    expected = [
        runner.generate(torch.tensor([p], device=runner.device), max_new_tokens=6) for p in prompts
    ]
    try:
        names = [engine.submit_tokens(p, max_new_tokens=6) for p in prompts]
        for _ in range(200):
            if not engine.core.has_unfinished:
                break
            engine.step()
        assert not engine.core.has_unfinished
        assert [engine.output(n).token_ids for n in names] == expected
        assert engine.metrics["preemptions"] > 0
        assert engine.metrics["recomputed_tokens"] > 0
        assert engine.metrics["kv_reserved_blocks"] == 0
        assert engine.metrics["kv_free_blocks"] + engine.metrics["prefix_evictable_blocks"] == 5
    finally:
        engine.close()
    assert worker.runtime.pool.manager.free_blocks == 5


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_pending_decode_fences_preemption_timeout_cancel_and_clear(engine_and_runner, backend):
    _, runner, _ = engine_and_runner
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=1024,
            num_blocks=6,
            max_batch_size=1,
            kv_policy="dynamic",
            prefix_backend=backend,
            **MODES["combined"],
        ),
    )
    runtime = worker.runtime
    runtime.eos = set()
    engine = Engine(EngineArgs(model="local"), core=EngineCore(worker))
    ids = [(i * 17 + 11) % 32000 for i in range(513)]
    expected = runner.generate(torch.tensor([ids], device=runner.device), max_new_tokens=6)
    try:
        low = engine.submit_tokens(ids, max_new_tokens=6)
        while runtime._pending is None:
            engine.step()
        high = engine.submit_tokens(ids, max_new_tokens=2, priority=10)
        engine.step()  # Resolves pending work before releasing any page.
        assert runtime._pending is None
        engine.step()
        assert engine.metrics["preemptions"] == 1
        engine.wait(high)
        engine.wait(low)
        assert engine.output(low).token_ids == expected
        timeout = engine.submit_tokens(ids, max_new_tokens=6, deadline=time.perf_counter() + 60)
        while runtime._pending is None:
            engine.step()
        runtime.requests[timeout].deadline = time.perf_counter() - 1
        engine.clear_prefix_cache()
        engine.step()
        assert runtime._pending is None
        engine.step()
        assert engine.get_request(timeout).status.value == "timed_out"
        cancel = engine.submit_tokens(ids, max_new_tokens=6)
        while runtime._pending is None:
            engine.step()
        engine.cancel(cancel)
        engine.clear_prefix_cache()
        assert runtime.pool.manager.free_blocks == 6
    finally:
        engine.close()


def test_auto_cuda_capacity_measures_native_weights_and_graph_headroom(engine_and_runner):
    _, runner, _ = engine_and_runner
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=1024,
            num_blocks=None,
            gpu_memory_utilization=0.16,
            memory_reserve_mb=64,
            kv_policy="dynamic",
            attention_backend="flash",
            cuda_graph=True,
        ),
    )
    runtime = worker.runtime
    try:
        assert runtime.capacity.automatic
        assert runtime.config.num_blocks > 0
        assert runtime.capacity.reserve_bytes == (64 + 256) * 1024**2
        assert runtime.capacity.model_bytes > sum(
            p.numel() * p.element_size() for p in runner.model.parameters()
        )
        req = runtime.add_request([1, 2, 3], max_new_tokens=3, ignore_eos=True)
        runtime.run()
        assert len(req.generated_ids) == 3
        assert runtime.pool.manager.free_blocks == runtime.config.num_blocks
    finally:
        worker.close()


def test_half_precision_full_and_incremental_logits_have_a_near_tie(engine_and_runner):
    """Rebatching can change greedy argmax when FP16 logits nearly coincide."""
    _, runner, _ = engine_and_runner
    worker = SingleGPUWorker.from_runner(runner, RuntimeConfig(context_length=1024, num_blocks=5))
    runtime = worker.runtime
    ids = [(i * 17 + 11 + 3 * 109) % 32000 for i in range(256)]
    try:
        full = runtime.add_request(ids + [198], max_new_tokens=2)
        incremental = runtime.add_request(ids, max_new_tokens=2)
        tensors, mq, mk = runtime._metadata([full], [257])
        with torch.inference_mode():
            a = runtime.model.logits(runtime.model(*tensors, True, mq, mk))[-1].float()
            tensors, mq, mk = runtime._metadata([incremental], [256])
            runtime.model(*tensors, True, mq, mk)
            incremental.cached_tokens = 256
            incremental.generated_ids.append(198)
            tensors, mq, mk = runtime._metadata([incremental], [1])
            b = runtime.model.logits(runtime.model(*tensors, False, mq, mk))[0].float()
        torch.testing.assert_close(a, b, atol=0.1, rtol=0.01)
        assert abs(a[198].item() - a[27].item()) < 0.03
        assert abs(b[198].item() - b[27].item()) < 0.03
    finally:
        worker.close()


def test_pending_last_output_honors_deadline_after_gpu_fence(engine_and_runner):
    _, runner, _ = engine_and_runner
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=512,
            num_blocks=4,
            max_batch_size=1,
            kv_policy="dynamic",
            attention_backend="flash",
            cuda_graph=True,
            async_decode=True,
        ),
    )
    runtime = worker.runtime
    runtime.eos = set()
    engine = Engine(EngineArgs(model="local"), core=EngineCore(worker))
    try:
        name = engine.submit_tokens([1, 2, 3], max_new_tokens=2)
        engine.step()
        engine.step()
        assert runtime._pending is not None
        runtime.requests[name].deadline = time.perf_counter() - 1
        engine.step()
        assert engine.get_request(name).status.value == "timed_out"
        assert len(engine.output(name).token_ids) == 1
        assert engine.metrics["completed_requests"] == 0
        assert engine.metrics["timed_out_requests"] == 1
        assert runtime.pool.manager.free_blocks == 4
        assert runtime._pending is None
    finally:
        engine.close()
