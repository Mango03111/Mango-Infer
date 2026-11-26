"""Bounded asynchronous streams backed by one dedicated Engine owner thread."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial

from mango.engine.engine import Engine
from mango.engine.output import GenerationOutput
from mango.engine.stream import StreamOutput, StreamState


class AsyncStream:
    """Single-consumer iterator. Use aclose() or an async context when abandoned."""

    def __init__(self, owner, state, buffer_size):
        self.owner = owner
        self.state = state
        self.request_id = state.request.request_id
        self.queue = asyncio.Queue(maxsize=buffer_size)
        self.done = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> StreamOutput:
        if self.done:
            raise StopAsyncIteration
        chunk = await self.queue.get()
        self.done = chunk.finished
        return chunk

    async def aclose(self):
        if not self.done:
            await self.owner.cancel(self.request_id)
        self.done = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()


class AsyncEngine:
    """Serializes Engine access without executing model work on the event loop.

    Construct with a factory so model initialization also runs on the owner
    thread. Once wrapped, do not call the underlying Engine from another thread.
    A full consumer queue cancels only that request and replaces its queued
    updates with a complete terminal snapshot; it never stalls other requests.
    """

    def __init__(self, factory, *, max_requests=128, stream_buffer_size=64):
        if type(max_requests) is not int or max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        if type(stream_buffer_size) is not int or stream_buffer_size <= 0:
            raise ValueError("stream_buffer_size must be a positive integer")
        self.factory = factory
        self.max_requests = max_requests
        self.buffer_size = stream_buffer_size
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mango-engine")
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._streams = {}
        self._engine = None
        self._pump = None
        self._closed = False
        self._fatal = None

    @classmethod
    def from_pretrained(cls, args, **kwargs):
        if args.data_parallel_size > 1:
            from mango.engine.dp_engine import DataParallelEngine

            return DataParallelEngine(args, **kwargs)
        return cls(partial(Engine.from_pretrained, args), **kwargs)

    async def _call(self, function, *args, **kwargs):
        # Do not release the operation lock while a cancelled await still has
        # a running Engine operation on the owner thread.
        future = asyncio.get_running_loop().run_in_executor(
            self._executor, partial(function, *args, **kwargs)
        )
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            await future
            raise

    async def start(self):
        async with self._lock:
            if self._closed:
                raise RuntimeError("async engine is closed")
            if self._engine is None:
                # A cancelled startup still owns the constructed model, allowing
                # aclose() to reclaim it rather than leaking an orphan engine.
                async def load():
                    self._engine = await self._call(self.factory)

                task = asyncio.create_task(load())
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    await self._call(self._engine.close)
                    self._engine = None
                    self._closed = True
                    self._executor.shutdown(wait=True)
                    raise
                except Exception:
                    self._closed = True
                    self._executor.shutdown(wait=True)
                    raise
            if self._pump is None:
                self._pump = asyncio.create_task(self._run())
        return self

    async def decode_tokens(self, token_ids) -> str:
        await self.start()
        async with self._lock:
            return await self._call(self._engine.decode_tokens, token_ids)

    async def encode_text(self, prompt: str) -> tuple[int, ...]:
        await self.start()
        async with self._lock:
            return await self._call(self._engine.encode_text, prompt)

    async def encode_chat(self, messages, **template_kwargs) -> tuple[int, ...]:
        await self.start()
        async with self._lock:
            return await self._call(self._engine.encode_chat, messages, **template_kwargs)

    async def submit(self, prompt, **kwargs) -> AsyncStream:
        return await self._submit("submit", prompt, **kwargs)

    async def submit_tokens(self, token_ids, **kwargs) -> AsyncStream:
        return await self._submit("submit_tokens", token_ids, **kwargs)

    async def _submit(self, method, input_data, **kwargs):
        await self.start()

        async def transaction():
            async with self._lock:
                if self._closed or self._fatal:
                    raise RuntimeError("async engine is unavailable") from self._fatal
                if len(self._streams) >= self.max_requests:
                    raise RuntimeError("async request capacity exceeded")

                def create():
                    rid = getattr(self._engine, method)(input_data, **kwargs)
                    return StreamState(self._engine.get_request(rid))

                state = await self._call(create)
                stream = AsyncStream(self, state, self.buffer_size)
                self._streams[stream.request_id] = stream
                self._wake.set()
                return stream

        task = asyncio.create_task(transaction())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Submission may already have reached the Engine. Wait for its ID
            # and cancel it before acknowledging caller cancellation.
            try:
                stream = await task
                await stream.aclose()
            except Exception as exc:  # noqa: BLE001 - preserve caller cancellation
                if not task.cancelled() and task.exception() is None:
                    self._fatal = exc
            raise

    def _step(self, states):
        if self._engine.core.has_unfinished:
            try:
                self._engine.step()
            except Exception:
                # EngineCore has already failed and fenced live requests. They
                # become ordinary terminal stream updates below.
                if any(not s.request.is_finished for s in states):
                    raise
        return [chunk for s in states if (chunk := s.update(self._engine)) is not None]

    async def _publish(self, chunks):
        for chunk in chunks:
            stream = self._streams.get(chunk.request_id)
            if stream is None:
                continue
            if stream.queue.full():
                # Backpressure is per request. Cancellation and pending GPU
                # fences stay on the same Engine owner thread.
                if not chunk.finished:

                    def stop(stream=stream, request_id=chunk.request_id):
                        self._engine.cancel(request_id)
                        stream.state.finished = False
                        stream.state.cursor = 0
                        stream.state.text = ""
                        return stream.state.update(self._engine)

                    chunk = await self._call(stop)
                    chunk = replace(
                        chunk,
                        finish_reason="slow_consumer",
                        error="stream consumer buffer capacity exceeded",
                    )
                else:
                    # Include all tokens if previous incremental chunks are
                    # dropped, so the terminal snapshot is self-contained.
                    def snapshot(stream=stream):
                        stream.state.finished = False
                        stream.state.cursor = 0
                        stream.state.text = ""
                        return stream.state.update(self._engine)

                    chunk = await self._call(snapshot)
                while not stream.queue.empty():
                    stream.queue.get_nowait()
            stream.queue.put_nowait(chunk)
            if chunk.finished:
                self._streams.pop(chunk.request_id, None)

    async def _run(self):
        try:
            while not self._closed:
                await self._wake.wait()
                async with self._lock:
                    if self._closed:
                        break
                    chunks = await self._call(self._step, [s.state for s in self._streams.values()])
                    await self._publish(chunks)
                    if not self._streams:
                        self._wake.clear()
                await asyncio.sleep(0)
        except Exception as exc:  # noqa: BLE001 - notify all streams on driver failure
            self._fatal = exc
            async with self._lock:

                def fail():
                    self._engine.close()
                    return [
                        c
                        for s in self._streams.values()
                        if (c := s.state.update(self._engine)) is not None
                    ]

                await self._publish(await self._call(fail))

    async def cancel(self, request_id):
        async with self._lock:
            stream = self._streams.get(request_id)
            if stream is not None:

                def stop():
                    self._engine.cancel(request_id)
                    return stream.state.update(self._engine)

                await self._publish([await self._call(stop)])

    async def metrics(self):
        async with self._lock:
            return await self._call(lambda: self._engine.metrics) if self._engine else {}

    async def generate_stream(self, prompt, **kwargs):
        stream = await self.submit(prompt, **kwargs)
        try:
            async for chunk in stream:
                yield chunk
        finally:
            await stream.aclose()

    async def generate(self, prompt, **kwargs):
        final, tokens = None, []
        async for chunk in self.generate_stream(prompt, **kwargs):
            tokens[chunk.token_offset :] = chunk.token_ids
            final = chunk
        return GenerationOutput(
            final.request_id,
            final.text,
            tuple(tokens),
            final.prompt_token_count,
            final.status,
            final.finish_reason,
            final.error,
        )

    async def _close(self):
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            self._wake.set()
            if self._engine is not None:

                def close():
                    self._engine.close()
                    return [
                        c
                        for s in self._streams.values()
                        if (c := s.state.update(self._engine)) is not None
                    ]

                await self._publish(await self._call(close))
        if self._pump:
            await self._pump
        self._executor.shutdown(wait=True)

    async def aclose(self):
        task = asyncio.create_task(self._close())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    @property
    def is_ready(self):
        return self._engine is not None and not self._closed and self._fatal is None

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc):
        await self.aclose()
