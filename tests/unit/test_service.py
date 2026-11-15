import asyncio
import json

from mango.engine import AsyncEngine
from mango.entrypoints.service import GenerationService
from tests.unit.test_streaming import make_engine


async def request(app, payload, *, disconnect_after=None, path="/generate", method="POST"):
    inbox = asyncio.Queue()
    await inbox.put({"type": "http.request", "body": json.dumps(payload).encode()})
    messages = []

    async def receive():
        return await inbox.get()

    async def send(message):
        messages.append(message)
        if disconnect_after is not None and len(messages) >= disconnect_after:
            await inbox.put({"type": "http.disconnect"})

    await app({"type": "http", "path": path, "method": method}, receive, send)
    return messages


def test_json_and_ndjson_service_match_and_release(tiny_dense_runner):
    async def run():
        async with AsyncEngine(lambda: make_engine(tiny_dense_runner)) as engine:
            app = GenerationService(engine)
            payload = {
                "prompt": "hello",
                "sampling": {
                    "max_new_tokens": 6,
                    "temperature": 0.8,
                    "top_k": 10,
                    "top_p": 0.9,
                    "min_p": 0.01,
                    "seed": 11,
                    "ignore_eos": True,
                },
            }
            batch = await request(app, payload)
            stream = await request(app, {**payload, "stream": True})
            expected = json.loads(batch[-1]["body"])
            assert expected["text_offset"] == expected["token_offset"] == 0
            assert expected["delta_text"] == expected["text"]
            chunks = [json.loads(m["body"]) for m in stream if m["type"] == "http.response.body"]
            tokens, text = [], ""
            for chunk in chunks:
                tokens[chunk["token_offset"] :] = chunk["token_ids"]
                text = text[: chunk["text_offset"]] + chunk["delta_text"]
            assert tokens == expected["token_ids"]
            assert text == expected["text"]
            assert sum(c["finished"] for c in chunks) == 1
            assert not stream[-1]["more_body"]
            assert (await engine.metrics())["kv_free_blocks"] == 32

    asyncio.run(asyncio.wait_for(run(), 10))


def test_disconnect_and_invalid_requests(tiny_dense_runner):
    async def run():
        async with AsyncEngine(lambda: make_engine(tiny_dense_runner)) as engine:
            app = GenerationService(engine)
            for payload in (
                {"prompt": ""},
                {"prompt": "hi", "sampling": {"top_p": 0}},
                {"prompt": "hi", "stream": "yes"},
                {"bad": 1},
                [],
                {"prompt": "hi", "sampling": {"unknown": 1}},
            ):
                response = await request(app, payload)
                assert response[0]["status"] == 400
            app_small = GenerationService(engine, max_body_bytes=2)
            assert (await request(app_small, {"prompt": "hello"}))[0]["status"] == 413
            await request(
                app,
                {"prompt": "hello", "sampling": {"max_new_tokens": 16}, "stream": True},
                disconnect_after=2,
            )
            metrics = await engine.metrics()
            assert metrics["cancelled_requests"] == 1
            assert metrics["kv_free_blocks"] == 32 and not engine._streams
            assert (await request(app, {}, path="/nope"))[0]["status"] == 404
            assert (await request(app, {}, path="/health", method="GET"))[0]["status"] == 200

    asyncio.run(asyncio.wait_for(run(), 10))


def test_disconnect_before_submit_and_lifespan(tiny_dense_runner):
    async def run():
        engine = AsyncEngine(lambda: make_engine(tiny_dense_runner))
        app = GenerationService(engine)
        inbox = asyncio.Queue()
        messages = []

        async def send(message):
            messages.append(message)

        await inbox.put({"type": "lifespan.startup"})
        await inbox.put({"type": "lifespan.shutdown"})
        await app({"type": "lifespan"}, inbox.get, send)
        assert [m["type"] for m in messages] == [
            "lifespan.startup.complete",
            "lifespan.shutdown.complete",
        ]
        assert engine._closed
        engine2 = AsyncEngine(lambda: make_engine(tiny_dense_runner))
        app2 = GenerationService(engine2)
        await inbox.put({"type": "http.disconnect"})
        await app2({"type": "http", "method": "POST", "path": "/generate"}, inbox.get, send)
        assert engine2._engine is None
        await engine2.aclose()

    asyncio.run(asyncio.wait_for(run(), 10))


def test_slow_http_sender_does_not_block_other_requests(tiny_dense_runner):
    async def run():
        async with AsyncEngine(
            lambda: make_engine(tiny_dense_runner), stream_buffer_size=2
        ) as engine:
            app = GenerationService(engine)
            inbox = asyncio.Queue()
            await inbox.put(
                {
                    "type": "http.request",
                    "body": json.dumps(
                        {
                            "prompt": "slow network",
                            "stream": True,
                            "sampling": {"max_new_tokens": 16},
                        }
                    ).encode(),
                }
            )
            blocked = asyncio.Event()
            release = asyncio.Event()
            messages = []

            async def send(message):
                messages.append(message)
                if message["type"] == "http.response.body" and not blocked.is_set():
                    blocked.set()
                    await release.wait()

            task = asyncio.create_task(
                app({"type": "http", "method": "POST", "path": "/generate"}, inbox.get, send)
            )
            await blocked.wait()
            healthy = await request(app, {"prompt": "healthy", "sampling": {"max_new_tokens": 2}})
            assert json.loads(healthy[-1]["body"])["status"] == "finished"
            for _ in range(100):
                if (await engine.metrics())["cancelled_requests"]:
                    break
                await asyncio.sleep(0.001)
            release.set()
            await task
            chunks = [json.loads(m["body"]) for m in messages if m["type"] == "http.response.body"]
            assert chunks[-1]["finished"] and chunks[-1]["finish_reason"] == "slow_consumer"
            assert chunks[-1]["token_offset"] == 0
            assert (await engine.metrics())["kv_free_blocks"] == 32

    asyncio.run(asyncio.wait_for(run(), 10))


def test_out_of_context_request_is_rejected_without_poisoning_other_streams(tiny_dense_runner):
    async def run():
        async with AsyncEngine(lambda: make_engine(tiny_dense_runner)) as engine:
            app = GenerationService(engine)
            good = await engine.submit("good", max_new_tokens=6)
            rejected = await request(
                app, {"prompt": "too long", "sampling": {"max_new_tokens": 1000}}
            )
            result = json.loads(rejected[-1]["body"])
            assert result["status"] == "rejected" and result["finished"]
            assert "context_length" in result["error"]
            chunks = [c async for c in good]
            assert chunks[-1].status == "finished"
            assert sum(len(c.token_ids) for c in chunks) == 6
            metrics = await engine.metrics()
            assert metrics["failed_requests"] == 0 and metrics["rejected_requests"] == 1
            assert metrics["kv_free_blocks"] == 32

    asyncio.run(asyncio.wait_for(run(), 10))
