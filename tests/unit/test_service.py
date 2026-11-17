import asyncio
import json

import pytest

from mango.engine import AsyncEngine
from mango.entrypoints.service import GenerationService
from tests.unit.test_streaming import make_engine


async def request(app, payload, *, disconnect_after=None, path="/generate", method="POST", headers=None):
    inbox = asyncio.Queue()
    await inbox.put({"type": "http.request", "body": json.dumps(payload).encode()})
    messages = []

    async def receive():
        return await inbox.get()

    async def send(message):
        messages.append(message)
        if disconnect_after is not None and len(messages) >= disconnect_after:
            await inbox.put({"type": "http.disconnect"})

    await app({"type": "http", "path": path, "method": method, "headers": headers or []}, receive, send)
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


@pytest.mark.parametrize("interval", [1, 4])
def test_slow_http_sender_does_not_block_other_requests(tiny_dense_runner, interval):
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
                            "stream_options": {"interval": interval},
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


def test_stream_versions_and_intervals_match_full_result(tiny_dense_runner):
    async def run():
        async with AsyncEngine(lambda: make_engine(tiny_dense_runner)) as engine:
            app = GenerationService(engine)
            payload = {
                "prompt": "hello", "sampling": {"max_new_tokens": 10, "ignore_eos": True},
            }
            expected = json.loads((await request(app, payload))[-1]["body"])
            for format in ("delta", "legacy"):
                for interval in (1, 4, 100):
                    messages = await request(app, {
                        **payload, "stream": True,
                        "stream_options": {"format": format, "interval": interval},
                    })
                    headers = dict(messages[0]["headers"])
                    assert headers[b"x-mango-stream-version"] == (
                        b"1" if format == "legacy" else b"2"
                    )
                    events = [json.loads(m["body"]) for m in messages[1:]]
                    tokens, text = [], ""
                    for event in events:
                        assert ("text" in event) == (format == "legacy")
                        if format == "delta":
                            assert event["version"] == 2
                        tokens[event["token_offset"]:] = event["token_ids"]
                        text = text[:event["text_offset"]] + event["delta_text"]
                    assert tokens == expected["token_ids"] and text == expected["text"]
                    assert events[0]["token_ids"] == tokens[:1]
                    assert sum(e["finished"] for e in events) == 1
                    if interval == 100:
                        assert len(events) == 2
            for options in ({"format": "sse"}, {"interval": 0}, {"interval": True},
                            {"interval": 1.2}, {"unknown": 1}, None, []):
                response = await request(app, {
                    **payload, "stream": True, "stream_options": options,
                })
                assert response[0]["status"] == 400
            assert (await request(app, {**payload, "stream_options": {}}))[0]["status"] == 400
            assert (await engine.metrics())["kv_free_blocks"] == 32

    asyncio.run(asyncio.wait_for(run(), 15))


def test_json_and_prometheus_metrics_exports(tiny_dense_runner):
    async def run():
        async with AsyncEngine(lambda: make_engine(tiny_dense_runner)) as engine:
            app = GenerationService(engine)
            response = await request(app, {"prompt": "hello", "sampling": {"max_new_tokens": 3}})
            assert json.loads(response[-1]["body"])["status"] == "finished"
            payload = json.loads((await request(app, {}, path="/metrics", method="GET"))[-1]["body"])
            assert payload["kv_free_blocks"] == 32
            assert payload["serving"]["counters"][
                'requests_total{kind="generate",status="finished"}'
            ] == 1
            prometheus = await request(app, {}, path="/metrics/prometheus", method="GET")
            assert prometheus[0]["status"] == 200
            assert b"mango_requests_total" in prometheus[-1]["body"]
            assert b"mango_request_duration_seconds_bucket" in prometheus[-1]["body"]

    asyncio.run(asyncio.wait_for(run(), 10))


def test_lifespan_warmup_runs_before_startup_complete(tiny_dense_runner):
    async def run():
        engine = AsyncEngine(lambda: make_engine(tiny_dense_runner))
        app = GenerationService(engine, warmup_prompt="warm up", warmup_tokens=1)
        inbox = asyncio.Queue()
        messages = []

        async def send(message):
            messages.append(message)

        await inbox.put({"type": "lifespan.startup"})
        await inbox.put({"type": "lifespan.shutdown"})
        await app({"type": "lifespan"}, inbox.get, send)
        assert [message["type"] for message in messages] == [
            "lifespan.startup.complete", "lifespan.shutdown.complete",
        ]
        assert engine._closed

    asyncio.run(asyncio.wait_for(run(), 15))


def test_service_probes_request_ids_auth_and_cors(tiny_dense_runner):
    async def run():
        engine = AsyncEngine(lambda: make_engine(tiny_dense_runner))
        app = GenerationService(
            engine, model_name="Qwen3-0.6B", api_keys=("secret",),
            cors_origins=("https://client.example",),
        )
        live = await request(app, {}, path="/health/live", method="GET")
        assert live[0]["status"] == 200
        assert dict(live[0]["headers"])[b"x-request-id"].startswith(b"req-")
        ready = await request(app, {}, path="/health/ready", method="GET")
        assert ready[0]["status"] == 503
        version = await request(app, {}, path="/version", method="GET")
        assert json.loads(version[-1]["body"])["model"] == "Qwen3-0.6B"
        await engine.start()
        unauthorized = await request(app, {"prompt": "hello"})
        assert unauthorized[0]["status"] == 401
        authorized = await request(
            app, {"prompt": "hello", "sampling": {"max_new_tokens": 1}},
            headers=[(b"authorization", b"Bearer secret"), (b"x-request-id", b"client-42")],
        )
        assert authorized[0]["status"] == 200
        assert dict(authorized[0]["headers"])[b"x-request-id"] == b"client-42"
        preflight = await request(
            app, {}, path="/generate", method="OPTIONS",
            headers=[(b"origin", b"https://client.example"),
                     (b"access-control-request-headers", b"authorization")],
        )
        assert preflight[0]["status"] == 204
        assert dict(preflight[0]["headers"])[b"access-control-allow-origin"] == b"https://client.example"
        await engine.aclose()

    asyncio.run(asyncio.wait_for(run(), 10))


def test_http_timeout_and_shutdown_timeout_are_bounded(tiny_dense_runner):
    async def run():
        async with AsyncEngine(lambda: make_engine(tiny_dense_runner)) as engine:
            app = GenerationService(engine, http_timeout_seconds=0.0001)
            response = await request(
                app, {"prompt": "timeout", "sampling": {"max_new_tokens": 64}}
            )
            assert response[0]["status"] == 504
            assert json.loads(response[-1]["body"])["type"] == "timeout_error"

    asyncio.run(asyncio.wait_for(run(), 10))
