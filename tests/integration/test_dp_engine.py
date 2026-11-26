"""Integration coverage for process-isolated online data parallel replicas."""

import asyncio
import json
import time

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from mango.distributed.errors import RequestCapacityExceeded
from mango.engine import AsyncEngine, EngineArgs, SamplingParams
from mango.engine.dp_engine import DataParallelEngine
from mango.entrypoints.service import GenerationService
from mango.entrypoints.streaming import StreamAccumulator


@pytest.fixture
def tiny_dp_checkpoint(tmp_path):
    torch.manual_seed(111)
    config = Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=64, tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).eval()
    model.save_pretrained(tmp_path, max_shard_size="2MB")
    words = ["<unk>", "user", "assistant", "explain", "key", "value", "cache",
             "describe", "memory", "hello", "slow", "output"]
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
        "{% if add_generation_prompt %}assistant{% endif %}"
    )
    tokenizer.save_pretrained(tmp_path)
    return str(tmp_path)


def test_two_process_replicas_route_stream_cancel_and_aggregate(tiny_dp_checkpoint):
    async def run():
        engine = AsyncEngine.from_pretrained(
            EngineArgs(
                model=tiny_dp_checkpoint, device="cpu", dtype="float32", data_parallel_size=2,
                num_blocks=16, block_size=4, context_length=64, token_budget=16,
            ),
            max_requests=2, stream_buffer_size=64,
        )
        try:
            await engine.start()
            first = await engine.submit(
                "explain key value cache", sampling_params=SamplingParams(
                    max_new_tokens=48, temperature=0, ignore_eos=True,
                ),
            )
            second = await engine.submit(
                "describe memory", sampling_params=SamplingParams(
                    max_new_tokens=16, temperature=0, ignore_eos=True,
                ),
            )
            assert first.replica.rank != second.replica.rank
            assert first.request_id != second.request_id
            with pytest.raises(RequestCapacityExceeded):
                await engine.submit_tokens((5, 7))
            first_chunk = await asyncio.wait_for(first.__anext__(), timeout=30)
            assert first_chunk.token_ids
            await asyncio.wait_for(first.aclose(), timeout=30)
            first_final = first.queue.get_nowait()
            assert first_final.finished and first_final.status.value == "cancelled"
            second_chunks = [chunk async for chunk in second]
            assert second_chunks[-1].finished
            assert second_chunks[-1].status.value == "finished"
            assert len(second.tokens) == 16
            metrics = await engine.metrics()
            assert metrics["dp_ready_replicas"] == 2
            assert metrics["dp_inflight_requests"] == 0
            assert metrics["completed_requests"] == 1
            assert len(metrics["dp_replicas"]) == 2
            assert sorted(replica["completed_requests"] for replica in metrics["dp_replicas"]) == [0, 1]
            assert metrics["cancelled_requests"] == 1
            assert metrics["kv_free_blocks"] == metrics["kv_total_blocks"]
            expired = await engine.submit_tokens((5, 7), deadline=time.perf_counter() - 1)
            expired_chunks = [chunk async for chunk in expired]
            assert len(expired_chunks) == 1 and expired_chunks[0].status.value == "timed_out"
            assert (await engine.metrics())["timed_out_requests"] == 1
            interrupted = await engine.submit_tokens((5, 7), sampling_params=SamplingParams(
                max_new_tokens=48, temperature=0, ignore_eos=True,
            ))
            failed_rank = interrupted.replica
            failed_rank.process.kill()
            await asyncio.wait_for(failed_rank.reader, timeout=10)
            interrupted_chunks = [chunk async for chunk in interrupted]
            assert sum(chunk.finished for chunk in interrupted_chunks) == 1
            assert interrupted_chunks[-1].finish_reason == "replica_unavailable"
            survivor = await engine.submit_tokens((5, 7), sampling_params=SamplingParams(
                max_new_tokens=2, temperature=0, ignore_eos=True,
            ))
            final = [chunk async for chunk in survivor][-1]
            assert final.finished and final.status.value == "finished"
            metrics = await engine.metrics()
            assert metrics["dp_ready_replicas"] == 1
            assert metrics["completed_requests"] == 2
            assert metrics["failed_requests"] == 1
        finally:
            await engine.aclose()

    asyncio.run(run())


def test_online_dp_validates_process_and_parallel_topology():
    for kwargs in (
        {"data_parallel_size": 1},
        {"data_parallel_size": 2, "tensor_parallel_size": 2},
        {"data_parallel_size": 2, "pipeline_parallel_size": 2},
    ):
        args = EngineArgs(model="unused", device="cpu", **kwargs)
        with pytest.raises(ValueError):
            DataParallelEngine(args)


def test_online_dp_native_openai_stream_and_disconnect(tiny_dp_checkpoint):
    async def call(app, path, payload, *, disconnect=False):
        inbox = asyncio.Queue()
        await inbox.put({"type": "http.request", "body": json.dumps(payload).encode()})
        response = []

        async def receive():
            return await inbox.get()

        async def send(message):
            response.append(message)
            if disconnect and message["type"] == "http.response.body" and message.get("more_body"):
                await inbox.put({"type": "http.disconnect"})

        await app({"type": "http", "method": "POST", "path": path}, receive, send)
        return response

    async def run():
        engine = AsyncEngine.from_pretrained(EngineArgs(
            model=tiny_dp_checkpoint, device="cpu", dtype="float32", data_parallel_size=2,
            num_blocks=8, block_size=4, context_length=64, token_budget=16,
        ))
        app = GenerationService(engine, model_name="dp-test")
        try:
            native = await call(app, "/generate", {
                "prompt": "hello", "stream": True,
                "sampling": {"max_new_tokens": 4, "temperature": 0, "ignore_eos": True},
            })
            native_chunks = [json.loads(message["body"]) for message in native
                             if message["type"] == "http.response.body" and message["body"]]
            accumulator = StreamAccumulator()
            for event in native_chunks:
                accumulator.update(event)
            assert native[0]["status"] == 200 and accumulator.finished
            assert len(accumulator.token_ids) == 4
            expected_prompt = await engine.encode_chat([{"role": "user", "content": "hello"}])
            assert native_chunks[0]["prompt_token_count"] == len(expected_prompt)

            openai = await call(app, "/v1/completions", {
                "model": "dp-test", "prompt": "hello", "stream": True,
                "max_tokens": 4, "temperature": 0,
            })
            assert openai[0]["status"] == 200
            openai_body = b"".join(message["body"] for message in openai[1:])
            assert b"data: [DONE]" in openai_body

            cancelled = await call(app, "/generate", {
                "prompt": "slow output", "stream": True,
                "sampling": {"max_new_tokens": 16, "temperature": 0, "ignore_eos": True},
            }, disconnect=True)
            assert cancelled[0]["status"] == 200
            metrics = await engine.metrics()
            assert metrics["dp_inflight_requests"] == 0
            assert metrics["kv_free_blocks"] == metrics["kv_total_blocks"]
            assert metrics["cancelled_requests"] == 1
        finally:
            await engine.aclose()

    asyncio.run(run())
