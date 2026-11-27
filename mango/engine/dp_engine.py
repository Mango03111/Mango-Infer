"""Single-host async engine with one independent process per DP replica."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from itertools import count

import torch

from mango.control.request import RequestStatus
from mango.distributed.dp.metrics import aggregate_metrics
from mango.distributed.errors import ReplicaUnavailable, RequestCapacityExceeded
from mango.engine.async_engine import AsyncStream
from mango.engine.dp_worker import run_replica
from mango.engine.model_launch import runtime_config_from_args, validate_model_launch
from mango.engine.output import GenerationOutput
from mango.engine.stream import StreamOutput
from mango.models import ModelConfig, Tokenizer

_STARTUP_TIMEOUT = 300
_CANCEL_TIMEOUT = 5
_METRICS_TIMEOUT = 2


class _Replica:
    def __init__(self, owner, context, rank, args):
        self.owner = owner
        self.rank = rank
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=run_replica, name=f"mango-dp-{rank}",
            args=(child, args, owner.max_requests, owner.buffer_size), daemon=True,
        )
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"mango-dp-{rank}-send")
        self.startup = asyncio.get_running_loop().create_future()
        self.receiver = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"mango-dp-{rank}-recv")
        self.reader = asyncio.create_task(self._read())
        self.ready = False
        self.requests = {}
        self.failed_requests = 0
        self.cancelled_requests = 0
        self.timed_out_requests = 0
        self.rejected_requests = 0
        self.completed_requests = 0
        self.metrics = {}
        self.metrics_reply = None

    async def _read(self):
        try:
            while True:
                kind, request_id, payload = await asyncio.get_running_loop().run_in_executor(
                    self.receiver, self.connection.recv,
                )
                if kind == "failed":
                    self.fail(payload)
                    return
                if kind == "ready":
                    self.ready = True
                    self.startup.set_result(None)
                elif kind == "metrics":
                    self.metrics = payload
                    if self.metrics_reply is not None and not self.metrics_reply.done():
                        self.metrics_reply.set_result(None)
                else:
                    self.owner._receive(self, kind, request_id, payload)
        except (EOFError, OSError):
            self.fail(f"DP replica {self.rank} exited")

    async def send(self, kind, request_id=None, payload=None):
        try:
            await asyncio.get_running_loop().run_in_executor(
                self.writer, self.connection.send, (kind, request_id, payload),
            )
        except (EOFError, OSError) as exc:
            message = f"DP replica {self.rank} connection closed"
            self.fail(message)
            raise ReplicaUnavailable(message) from exc

    def fail(self, message):
        self.ready = False
        if not self.startup.done():
            self.startup.set_result(message)
        if self.metrics_reply is not None and not self.metrics_reply.done():
            self.metrics_reply.set_result(None)
        for stream in tuple(self.requests.values()):
            self.owner._fail(stream, message)

    async def snapshot(self):
        if self.ready:
            try:
                async with asyncio.timeout(_METRICS_TIMEOUT):
                    if self.metrics_reply is None or self.metrics_reply.done():
                        self.metrics_reply = asyncio.get_running_loop().create_future()
                        await self.send("metrics")
                    await asyncio.shield(self.metrics_reply)
            except (TimeoutError, ReplicaUnavailable):
                pass
        return {
            "rank": self.rank, "ready": self.ready, "inflight_requests": len(self.requests),
            "completed_requests": self.completed_requests, "failed_requests": self.failed_requests,
            "cancelled_requests": self.cancelled_requests,
            "timed_out_requests": self.timed_out_requests,
            "rejected_requests": self.rejected_requests,
            "engine": self.metrics,
        }

    async def close(self):
        if self.ready:
            with suppress(TimeoutError, ReplicaUnavailable):
                await asyncio.wait_for(self.send("stop"), _CANCEL_TIMEOUT)
        await asyncio.to_thread(self.process.join, _CANCEL_TIMEOUT)
        if self.process.is_alive():
            self.process.kill()
            await asyncio.to_thread(self.process.join)
        await self.reader
        self.connection.close()
        self.process.close()
        self.writer.shutdown(wait=True)
        self.receiver.shutdown(wait=True)


class _DPStream(AsyncStream):
    def __init__(self, owner, replica, request_id, prompt_tokens):
        self.owner = owner
        self.replica = replica
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self.queue = asyncio.Queue(maxsize=owner.buffer_size)
        self.done = False
        self.accepted = asyncio.get_running_loop().create_future()
        self.completed = asyncio.Event()
        self.cancel_task = None
        self.tokens = []
        self.text = ""


class DataParallelEngine:
    """Dispatch the AsyncEngine API to isolated local replicas with bounded queues."""

    def __init__(self, args, *, max_requests=128, stream_buffer_size=64):
        if type(max_requests) is not int or max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        if type(stream_buffer_size) is not int or stream_buffer_size <= 0:
            raise ValueError("stream_buffer_size must be a positive integer")
        if args.data_parallel_size < 2 or args.tensor_parallel_size != 1 or args.pipeline_parallel_size != 1:
            raise ValueError("online DP requires DP >= 2 and TP=PP=1")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("start online DP as one process without torchrun")
        device = torch.device(args.device)
        first_device = device.index or 0
        if device.type == "cuda" and first_device + args.data_parallel_size > torch.cuda.device_count():
            raise ValueError("online DP requires one visible CUDA device per replica")
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("online DP requires a CPU or CUDA device")
        self.args = args
        self.devices = tuple(
            f"cuda:{first_device + rank}" if device.type == "cuda" else "cpu"
            for rank in range(args.data_parallel_size)
        )
        self.max_requests = max_requests
        self.buffer_size = stream_buffer_size
        self._replicas = []
        self._streams = {}
        self._request_ids = count(1)
        self._next_rank = 0
        self._closed = False
        self._start_task = None
        self._close_task = None
        self._tokenizer = None

    async def _start(self):
        def load_tokenizer():
            config = ModelConfig(
                self.args.model, dtype=self.args.dtype, quantization=self.args.quantization,
            )
            validate_model_launch(
                runtime_config_from_args(self.args), config,
                tuple(torch.device(device) for device in self.devices), online_dp=True,
            )
            return Tokenizer.from_pretrained(str(config.model_path), trust_remote_code=config.trust_remote_code)

        self._tokenizer = await asyncio.to_thread(load_tokenizer)
        if self._closed:
            raise ReplicaUnavailable("online DP engine is closed")
        context = multiprocessing.get_context("spawn")
        try:
            for rank, device in enumerate(self.devices):
                replica_args = replace(self.args, data_parallel_size=1, device=device)
                self._replicas.append(_Replica(self, context, rank, replica_args))
            await asyncio.wait(
                [replica.startup for replica in self._replicas], timeout=_STARTUP_TIMEOUT,
            )
            errors = [replica.startup.result() if replica.startup.done() else "startup timed out"
                      for replica in self._replicas]
            if any(errors) or not all(replica.ready for replica in self._replicas):
                raise ReplicaUnavailable(f"online DP startup failed: {errors}")
        except BaseException:
            await self.aclose()
            raise

    async def start(self):
        if self._closed:
            raise ReplicaUnavailable("online DP engine is closed")
        if self._start_task is None:
            self._start_task = asyncio.create_task(self._start())
        await asyncio.shield(self._start_task)
        return self

    @property
    def is_ready(self):
        return not self._closed and any(replica.ready for replica in self._replicas)

    async def encode_text(self, prompt):
        await self.start()
        return tuple(await asyncio.to_thread(self._tokenizer.encode, prompt))

    async def encode_chat(self, messages, **options):
        await self.start()
        return tuple(await asyncio.to_thread(self._tokenizer.encode_chat, messages, **options))

    async def decode_tokens(self, token_ids):
        await self.start()
        return await asyncio.to_thread(self._tokenizer.decode, token_ids)

    async def submit(self, prompt, **options):
        return await self._submit("submit_text", prompt, 0, options)

    def _choose_replica(self):
        available = [replica for replica in self._replicas if replica.ready]
        if not available:
            raise ReplicaUnavailable("no online DP replica is available")
        replica = min(available, key=lambda candidate: (
            len(candidate.requests), (candidate.rank - self._next_rank) % len(self.devices),
        ))
        self._next_rank = (replica.rank + 1) % len(self.devices)
        return replica

    async def submit_tokens(self, token_ids, **options):
        tokens = tuple(token_ids)
        return await self._submit("submit_tokens", tokens, len(tokens), options)

    async def _submit(self, operation, value, prompt_tokens, options, *, replica=None):
        await self.start()
        if len(self._streams) >= self.max_requests:
            raise RequestCapacityExceeded("async request capacity exceeded")
        if replica is None:
            replica = self._choose_replica()
        request_id = f"req-{next(self._request_ids)}"
        stream = _DPStream(self, replica, request_id, prompt_tokens)
        self._streams[request_id] = replica.requests[request_id] = stream
        try:
            await replica.send(operation, request_id, (value, options))
            error = await asyncio.shield(stream.accepted)
            if error is not None:
                raise error
        except asyncio.CancelledError:
            await self.cancel(request_id)
            raise
        except Exception:
            self._release(stream)
            raise
        return stream

    def _release(self, stream):
        self._streams.pop(stream.request_id, None)
        stream.replica.requests.pop(stream.request_id, None)
        stream.completed.set()

    def _terminal(self, stream, status, reason, error=None):
        return StreamOutput(
            stream.request_id, tuple(stream.tokens), 0, stream.text, stream.text, 0,
            stream.prompt_tokens, status, True, reason, error,
        )

    def _put_terminal(self, stream, chunk):
        if stream.queue.full() or chunk.token_offset == 0:
            while not stream.queue.empty():
                stream.queue.get_nowait()
            chunk = self._terminal(stream, chunk.status, chunk.finish_reason, chunk.error)
        stream.queue.put_nowait(chunk)
        counter = {
            RequestStatus.FINISHED: "completed_requests",
            RequestStatus.FAILED: "failed_requests",
            RequestStatus.CANCELLED: "cancelled_requests",
            RequestStatus.TIMED_OUT: "timed_out_requests",
            RequestStatus.REJECTED: "rejected_requests",
        }.get(chunk.status)
        if counter is not None:
            setattr(stream.replica, counter, getattr(stream.replica, counter) + 1)
        self._release(stream)

    def _fail(self, stream, message, *, reason="replica_unavailable"):
        if not stream.accepted.done():
            stream.accepted.set_result(ReplicaUnavailable(message))
        self._put_terminal(stream, self._terminal(stream, RequestStatus.FAILED, reason, message))

    def _receive(self, replica, kind, request_id, payload):
        stream = replica.requests.get(request_id)
        if stream is None:
            return
        if kind == "accepted":
            stream.accepted.set_result(None)
        elif kind == "error":
            invalid, message = payload
            if not stream.accepted.done() and invalid:
                stream.accepted.set_result(ValueError(message))
                self._release(stream)
            else:
                self._fail(stream, message, reason="error")
        elif kind == "cancelled":
            if not stream.accepted.done():
                stream.accepted.set_result(ReplicaUnavailable("request cancelled before admission"))
            reason, error = stream.cancel_reason
            self._put_terminal(stream, self._terminal(stream, RequestStatus.CANCELLED, reason, error))
        elif kind == "chunk":
            chunk = replace(payload, request_id=request_id)
            stream.tokens[chunk.token_offset:] = chunk.token_ids
            stream.text = chunk.text
            stream.prompt_tokens = chunk.prompt_token_count
            if stream.cancel_task is not None:
                return
            if chunk.finished:
                self._put_terminal(stream, chunk)
            elif stream.queue.full():
                self._schedule_cancel(stream, "slow_consumer", "stream consumer buffer capacity exceeded")
            else:
                stream.queue.put_nowait(chunk)

    def _schedule_cancel(self, stream, reason, error=None):
        if stream.cancel_task is None:
            stream.cancel_reason = (reason, error)
            stream.cancel_task = asyncio.create_task(self._cancel(stream))
        return stream.cancel_task

    async def _cancel(self, stream):
        if stream.completed.is_set():
            return
        try:
            async with asyncio.timeout(_CANCEL_TIMEOUT):
                await stream.replica.send("cancel", stream.request_id)
                await stream.completed.wait()
        except ReplicaUnavailable:
            pass
        except TimeoutError:
            stream.replica.fail(f"DP replica {stream.replica.rank} did not acknowledge cancellation")
            if stream.replica.process.is_alive():
                stream.replica.process.kill()

    async def cancel(self, request_id):
        stream = self._streams.get(request_id)
        if stream is not None:
            await asyncio.shield(self._schedule_cancel(stream, "cancelled"))

    async def metrics(self):
        return aggregate_metrics(await asyncio.gather(*(replica.snapshot() for replica in self._replicas)))

    async def warmup(self, prompt, **options):
        await self.start()
        for replica in self._replicas:
            stream = await self._submit("submit_text", prompt, 0, options, replica=replica)
            async with stream:
                async for chunk in stream:
                    if chunk.finished and chunk.status != RequestStatus.FINISHED:
                        raise ReplicaUnavailable(chunk.error or "online DP warmup failed")

    async def generate_stream(self, prompt, **options):
        stream = await self.submit(prompt, **options)
        async with stream:
            async for chunk in stream:
                yield chunk

    async def generate(self, prompt, **options):
        tokens = []
        async for chunk in self.generate_stream(prompt, **options):
            tokens[chunk.token_offset:] = chunk.token_ids
        return GenerationOutput(chunk.request_id, chunk.text, tuple(tokens), chunk.prompt_token_count,
                                chunk.status, chunk.finish_reason, chunk.error)

    async def aclose(self):
        self._closed = True
        if self._close_task is None:
            async def close_replicas():
                await asyncio.gather(*(replica.close() for replica in self._replicas))

            self._close_task = asyncio.create_task(close_replicas())
        await asyncio.shield(self._close_task)

    async def __aenter__(self):
        return await self.start()

    async def __aexit__(self, *exc):
        await self.aclose()
