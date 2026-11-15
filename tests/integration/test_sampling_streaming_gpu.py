"""Real-checkpoint sampling, streaming and asynchronous cleanup on one GPU."""

import asyncio
import os

import pytest
import torch

from mango.compute.runtime import RuntimeConfig
from mango.engine import (
    AsyncEngine,
    Engine,
    EngineArgs,
    EngineCore,
    SamplingParams,
    SingleGPUWorker,
)
from tests.integration.test_engine_integration_gpu import engine_and_runner as _fixture

engine_and_runner = _fixture
pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1", reason="set MANGO_GPU_TESTS=1 on a free CUDA device"
)


def create(runner, tokenizer, mode):
    options = (
        {}
        if mode == "eager"
        else {
            "attention_backend": "flash",
            "fast_ops": True,
            "cuda_graph": True,
            "async_decode": mode == "combined",
            "compile_prefill": mode == "combined",
        }
    )
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=512, num_blocks=8, max_batch_size=4, token_budget=512, **options
        ),
        tokenizer=tokenizer,
    )
    return Engine(EngineArgs(model="local", device="cuda:0"), core=EngineCore(worker))


@pytest.mark.parametrize("mode", ["eager", "graph", "combined"])
def test_seeded_stream_batch_and_mixed_parameters(engine_and_runner, mode):
    _, runner, tokenizer = engine_and_runner
    engine = create(runner, tokenizer, mode)
    params = SamplingParams(12, 0.75, 20, 0.9, 0.05, True, 733)
    try:
        expected = engine.generate("请解释 KV Cache。", sampling_params=params)
        chunks = list(engine.generate_stream("请解释 KV Cache。", sampling_params=params))
        assert tuple(t for c in chunks for t in c.token_ids) == expected.token_ids
        assert chunks[-1].text == expected.text and sum(c.finished for c in chunks) == 1
        one = engine.submit("请解释 KV Cache。", sampling_params=params)
        two = engine.submit(
            "其他请求", sampling_params=SamplingParams(7, 1.1, 5, 0.7, 0.1, True, 9)
        )
        three = engine.submit("greedy", sampling_params=SamplingParams(3, ignore_eos=True))
        engine.run()
        assert engine.output(one).token_ids == expected.token_ids
        assert len(engine.output(two).token_ids) == 7
        assert len(engine.output(three).token_ids) == 3
        assert engine.metrics["kv_free_blocks"] == 8
        assert engine.metrics["worker_requests"] == 0
        if mode != "eager":
            assert engine.metrics["graph_replays"] > 0
    finally:
        engine.close()


def test_gpu_probability_filters_and_seeded_batch_isolation():
    from types import SimpleNamespace

    from mango.compute.sampling import filtered_probabilities, sample_batch

    params = SamplingParams(temperature=1, top_k=3, top_p=0.9, min_p=0.4, seed=17)
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05], device="cuda").log()
    probs, indices = filtered_probabilities(logits, params)
    mass = torch.zeros(4, device="cuda")
    mass[indices] = probs / probs.sum()
    torch.testing.assert_close(mass, torch.tensor([0.625, 0.375, 0, 0], device="cuda"))
    make = lambda: SimpleNamespace(
        temperature=1,
        sampling_params=params,
        generator=torch.Generator(device="cuda").manual_seed(17),
    )
    one, two, other = make(), make(), make()
    for _ in range(20):
        assert (
            sample_batch(logits[None], [one])[0]
            == sample_batch(logits.repeat(2, 1), [other, two])[1]
        )


def test_async_gpu_cancel_disconnect_and_reclaim(engine_and_runner):
    _, runner, tokenizer = engine_and_runner

    async def run():
        async with AsyncEngine(lambda: create(runner, tokenizer, "combined")) as engine:
            params = SamplingParams(16, 0.8, 10, 0.9, 0.01, True, 17)
            one = await engine.submit("请求一", sampling_params=params)
            two = await engine.submit("请求二", sampling_params=params)
            await anext(two)
            await two.aclose()
            chunks = [c async for c in one]
            assert chunks[-1].finished
            assert sum(len(c.token_ids) for c in chunks) == 16
            metrics = await engine.metrics()
            assert metrics["kv_free_blocks"] == 8
            assert metrics["worker_requests"] == 0
            assert metrics["unfinished_requests"] == 0

    asyncio.run(asyncio.wait_for(run(), 120))
