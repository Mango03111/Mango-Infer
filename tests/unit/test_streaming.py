import asyncio
import threading
import time

import pytest

from mango.compute.runtime import RuntimeConfig
from mango.engine import (
    AsyncEngine,
    Engine,
    EngineArgs,
    EngineCore,
    SamplingParams,
    SingleGPUWorker,
)
from mango.engine.stream import StreamState


class Tokenizer:
    def encode_chat(self, messages):
        return [1, 2, 3]

    def decode(self, ids):
        return "".join(chr(0x4E00 + i) for i in ids)


def make_engine(runner):
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=64,
            block_size=2,
            num_blocks=32,
            token_budget=4,
            max_batch_size=4,
        ),
        tokenizer=Tokenizer(),
    )
    worker.runtime.eos = set()
    return Engine(EngineArgs(model="test", max_completed_requests=1), core=EngineCore(worker))


def test_stream_matches_batch_tokens_text_and_terminal(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner)
    try:
        params = SamplingParams(8, 0.8, 10, 0.9, 0.05, True, 7)
        expected = engine.generate("hello", sampling_params=params)
        chunks = list(engine.generate_stream("hello", sampling_params=params))
        tokens, text = [], ""
        for chunk in chunks:
            tokens[chunk.token_offset :] = chunk.token_ids
            text = text[: chunk.text_offset] + chunk.delta_text
            assert text == chunk.text
        assert tuple(tokens) == expected.token_ids
        assert text == expected.text
        assert sum(c.finished for c in chunks) == 1
        assert chunks[-1].finish_reason == "length"
        assert engine.metrics["kv_free_blocks"] == 32
    finally:
        engine.close()


def test_close_sync_stream_cancels_and_reclaims(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner)
    try:
        stream = engine.generate_stream("hello", max_new_tokens=12)
        chunk = next(stream)
        stream.close()
        assert engine.get_request(chunk.request_id).status == "cancelled"
        assert engine.metrics["kv_free_blocks"] == 32
        assert engine.metrics["worker_requests"] == 0
    finally:
        engine.close()


def test_text_offsets_support_incomplete_unicode_and_rewrites():
    from mango.control.request import Request, RequestStatus

    req = Request("r", "hello")
    state = StreamState(req)

    class Decoder:
        def _decode(self, ids):
            return {1: "\ufffd", 2: "中", 3: "中文", 4: "中文。"}[len(ids)]

    decoder = Decoder()
    text = ""
    for token in range(4):
        req.generated_token_ids.append(token)
        if token == 3:
            req.status = RequestStatus.FINISHED
        chunk = state.update(decoder)
        text = text[: chunk.text_offset] + chunk.delta_text
        assert text == chunk.text
        if token == 0:
            assert text == ""
    assert text == "中文。"
    assert state.update(decoder) is None


def test_async_concurrent_streams_cancel_and_event_loop_progress(tiny_dense_runner):
    async def run():
        thread_ids = set()
        loop_thread = threading.get_ident()

        def factory():
            engine = make_engine(tiny_dense_runner)
            original = engine.step

            def slow_step():
                thread_ids.add(threading.get_ident())
                time.sleep(0.01)
                return original()

            engine.step = slow_step
            return engine

        async with AsyncEngine(factory) as engine:
            one = await engine.submit("one", max_new_tokens=8)
            two = await engine.submit("two", max_new_tokens=8)
            cancelled = await engine.submit("cancel", max_new_tokens=12)
            await engine.cancel(cancelled.request_id)
            ticks = 0

            async def consume(stream):
                chunks = [c async for c in stream]
                assert sum(c.finished for c in chunks) == 1
                return chunks

            tasks = [asyncio.create_task(consume(s)) for s in (one, two, cancelled)]
            while not all(t.done() for t in tasks):
                ticks += 1
                await asyncio.sleep(0.001)
            a, b, c = await asyncio.gather(*tasks)
            assert a[-1].text == b[-1].text
            assert sum(len(x.token_ids) for x in a) == 8
            assert c[-1].status == "cancelled"
            metrics = await engine.metrics()
            assert metrics["kv_free_blocks"] == 32 and metrics["worker_requests"] == 0
            assert ticks > 10 and thread_ids and loop_thread not in thread_ids

    asyncio.run(asyncio.wait_for(run(), 10))


def test_async_backpressure_capacity_and_early_close(tiny_dense_runner):
    async def run():
        async with AsyncEngine(
            lambda: make_engine(tiny_dense_runner), max_requests=2, stream_buffer_size=1
        ) as engine:
            slow = await engine.submit("slow", max_new_tokens=16)
            # Never consume: request must be cancelled rather than stall pump.
            while slow.request_id in engine._streams:
                await asyncio.sleep(0.001)
            final = await anext(slow)
            assert final.finished and final.status == "cancelled"
            assert final.token_offset == 0 and len(final.token_ids) > 0
            healthy = await engine.submit("healthy", max_new_tokens=8)
            await anext(healthy)
            await healthy.aclose()
            assert (await engine.metrics())["kv_free_blocks"] == 32
            result = await engine.generate("later", max_new_tokens=1)
            assert len(result.token_ids) == 1

    asyncio.run(asyncio.wait_for(run(), 10))


def test_async_shutdown_notifies_waiters_and_rejects_new_work(tiny_dense_runner):
    async def run():
        engine = AsyncEngine(lambda: make_engine(tiny_dense_runner))
        stream = await engine.submit("close", max_new_tokens=16)
        await engine.aclose()
        chunks = [c async for c in stream]
        assert chunks[-1].status == "cancelled"
        assert sum(c.finished for c in chunks) == 1
        with pytest.raises(RuntimeError, match="closed"):
            await engine.submit("later")
        await engine.aclose()

    asyncio.run(asyncio.wait_for(run(), 10))


def test_seeded_chunking_and_recompute_do_not_consume_discarded_draws(tiny_dense_runner):
    from mango.compute.runtime import SingleGPURuntime

    params = SamplingParams(8, 0.8, 20, 0.9, 0.01, True, 37)
    outputs = []
    for budget in (2, 16):
        runtime = SingleGPURuntime(
            tiny_dense_runner,
            RuntimeConfig(
                context_length=64,
                block_size=2,
                num_blocks=32,
                token_budget=budget,
            ),
        )
        try:
            req = runtime.add_request([1, 2, 3, 4, 5], sampling_params=params)
            runtime.run()
            outputs.append(req.generated_ids)
        finally:
            runtime.close()
    assert outputs[0] == outputs[1]
    runtime = SingleGPURuntime(
        tiny_dense_runner,
        RuntimeConfig(
            context_length=64,
            block_size=2,
            num_blocks=32,
            token_budget=2,
            kv_policy="dynamic",
        ),
    )
    try:
        req = runtime.add_request([1, 2, 3, 4, 5], sampling_params=params)
        while len(req.generated_ids) < 3:
            runtime.step()
        runtime._preempt(req.request_id)
        runtime.run()
        assert req.generated_ids == outputs[0]
        assert runtime.stats["recomputed_tokens"] > 0
    finally:
        runtime.close()


def test_async_submission_cancellation_failure_and_capacity(tiny_dense_runner):
    async def run():
        created = []

        def factory():
            engine = make_engine(tiny_dense_runner)
            original = engine.submit

            def slow_submit(*args, **kwargs):
                time.sleep(0.02)
                return original(*args, **kwargs)

            engine.submit = slow_submit
            created.append(engine)
            return engine

        async with AsyncEngine(factory, max_requests=1) as engine:
            task = asyncio.create_task(engine.submit("cancel while submitting", max_new_tokens=8))
            await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not engine._streams
            assert (await engine.metrics())["kv_free_blocks"] == 32
            stream = await engine.submit("active", max_new_tokens=16)
            with pytest.raises(RuntimeError, match="capacity"):
                await engine.submit("overload")
            await stream.aclose()

            def fail(*args, **kwargs):
                raise RuntimeError("injected device failure")

            created[0].core.executor.runtime.model.forward = fail
            failed = await engine.submit("fail", max_new_tokens=8)
            chunks = [c async for c in failed]
            assert chunks[-1].status == "failed"
            assert "injected device failure" in chunks[-1].error
            assert (await engine.metrics())["kv_free_blocks"] == 32

    asyncio.run(asyncio.wait_for(run(), 10))


def test_startup_cancellation_reclaims_constructed_engine(tiny_dense_runner):
    async def run():
        created = []

        def factory():
            time.sleep(0.03)
            engine = make_engine(tiny_dense_runner)
            created.append(engine)
            return engine

        engine = AsyncEngine(factory)
        task = asyncio.create_task(engine.start())
        await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine._closed and created[0].core._closed
        await engine.aclose()

    asyncio.run(asyncio.wait_for(run(), 10))


def test_stream_reports_failure_and_timeout_without_hanging(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner)

    def fail(*args, **kwargs):
        raise RuntimeError("failed forward")

    engine.core.executor.runtime.model.forward = fail
    try:
        chunks = list(engine.generate_stream("hello"))
        assert len(chunks) == 1 and chunks[0].status == "failed"
        assert chunks[0].finished and not chunks[0].token_ids
        assert engine.metrics["kv_free_blocks"] == 32
    finally:
        engine.close()


def test_ignore_eos_is_propagated_from_sampling_params(tiny_dense_runner):
    engine = make_engine(tiny_dense_runner)
    try:
        expected = engine.generate("hello", max_new_tokens=1).token_ids[0]
        engine.core.executor.runtime.eos = {expected}
        stopped = engine.generate("hello", max_new_tokens=4)
        assert len(stopped.token_ids) == 1 and stopped.finish_reason == "eos"
        ignored = engine.generate("hello", sampling_params=SamplingParams(4, ignore_eos=True))
        assert len(ignored.token_ids) == 4 and ignored.finish_reason == "length"
    finally:
        engine.close()


def test_async_expiry_delivers_empty_terminal_and_close_is_cancellation_safe(tiny_dense_runner):
    async def run():
        engine = AsyncEngine(lambda: make_engine(tiny_dense_runner))
        stream = await engine.submit("expired", deadline=time.perf_counter() - 1)
        chunks = [c async for c in stream]
        assert len(chunks) == 1 and chunks[0].status == "timed_out"
        assert chunks[0].finished and chunks[0].token_ids == ()
        active = await engine.submit("close while awaiting", max_new_tokens=16)
        closer = asyncio.create_task(engine.aclose())
        await asyncio.sleep(0)
        closer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closer
        final = [c async for c in active]
        assert final[-1].finished and final[-1].status == "cancelled"
        assert not engine._streams and engine._closed and engine._executor._shutdown

    asyncio.run(asyncio.wait_for(run(), 10))
