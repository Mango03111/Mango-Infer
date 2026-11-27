import asyncio
import json

import pytest

from mango.entrypoints.openai.api_server import OpenAIService
from mango.entrypoints.openai.protocol import ProtocolError, TextRequest


def test_protocol_validation_and_sampling():
    request = TextRequest.parse(
        {"model": "qwen", "max_tokens": 4, "temperature": 0.7, "top_p": 0.8,
         "top_k": 3, "stop": ["END"], "seed": 2, "thinking": False},
        model="qwen", allowed={"model", "max_tokens", "temperature", "top_p", "top_k",
                                 "stop", "seed", "thinking"},
    )
    assert request.sampling().max_new_tokens == 4 and request.stop == ("END",)
    with pytest.raises(ProtocolError, match="model"):
        TextRequest.parse({"model": "other"}, model="qwen", allowed={"model"})
    with pytest.raises(ProtocolError, match="unsupported"):
        TextRequest.parse({"model": "qwen", "bad": 1}, model="qwen", allowed={"model"})
    with pytest.raises(ProtocolError):
        TextRequest.parse({"model": "qwen", "stop": []}, model="qwen", allowed={"model", "stop"})
    with pytest.raises(ProtocolError, match="conflict"):
        TextRequest.parse({"model": "qwen", "max_tokens": 2, "max_completion_tokens": 3},
                          model="qwen", allowed={"model", "max_tokens", "max_completion_tokens"})
    with pytest.raises(ProtocolError, match="stream option"):
        TextRequest.parse({"model": "qwen", "stream_options": {"bad": True}},
                          model="qwen", allowed={"model", "stream_options"})


def test_thinking_visibility_and_stop():
    visible = OpenAIService._stop_at("prefix STOP trailing", ("STOP",))
    assert visible == 7
    from mango.entrypoints.openai.api_server import _VisibleText
    value = _VisibleText()
    assert value.update("<think>hidden", include_thinking=False) == ""
    assert value.update("<think>hidden</think>answer", include_thinking=False) == "answer"
    assert value.update("<think>hidden</think>answer", include_thinking=True).startswith("<think>")


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.chunks:
            raise StopAsyncIteration
        return self.chunks.pop(0)

    async def aclose(self):
        self.closed = True


class FakeEngine:
    def __init__(self, stream):
        self.stream = stream

    async def decode_tokens(self, token_ids):
        return "ans"

    async def encode_text(self, prompt):
        return (1, 2)

    async def encode_chat(self, messages, **kwargs):
        assert messages[0]["role"] == "system"
        assert kwargs.get("enable_thinking") is False
        return (1, 2, 3)

    async def submit_tokens(self, token_ids, **kwargs):
        return self.stream


async def call(app, payload, path):
    inbox = asyncio.Queue()
    await inbox.put({"type": "http.request", "body": json.dumps(payload).encode()})
    messages = []
    async def receive():
        return await inbox.get()
    async def send(message):
        messages.append(message)
    await app({"type": "http", "method": "POST", "path": path}, receive, send)
    return messages


def test_chat_and_completion_json_and_sse():
    from mango.control.request import RequestStatus
    from mango.engine.stream import StreamOutput
    chunks = [
        StreamOutput("r", (4,), 0, "<think>x</think>ans", "<think>x</think>ans", 0, 3,
                     RequestStatus.FINISHED, True, "length")
    ]
    async def run():
        engine = FakeEngine(FakeStream(chunks.copy()))
        app = OpenAIService(engine, model_name="qwen")
        messages = await call(app, {"model": "qwen", "messages": [{"role": "system", "content": "s"},
                         {"role": "user", "content": "u"}], "thinking": False,
                         "max_tokens": 4}, "/v1/chat/completions")
        payload = json.loads(messages[-1]["body"])
        assert payload["choices"][0]["message"]["content"] == "ans"
        assert payload["usage"]["completion_tokens"] == 1
        engine.stream = FakeStream(chunks.copy())
        messages = await call(app, {"model": "qwen", "prompt": "u", "stream": True,
                                    "stop": "ZZ"}, "/v1/completions")
        assert messages[0]["status"] == 200
        body = b"".join(m["body"] for m in messages[1:])
        assert b"[DONE]" in body and b"text_completion.chunk" in body
    asyncio.run(run())


def test_models_and_reject_unsupported():
    async def run():
        app = OpenAIService(FakeEngine(FakeStream([])), model_name="qwen")
        messages = []
        async def receive(): return {"type": "http.request", "body": b"{}"}
        async def send(message): messages.append(message)
        await app({"type": "http", "method": "GET", "path": "/v1/models"}, receive, send)
        assert messages[0]["status"] == 200
        assert dict(messages[0]["headers"])[b"content-type"] == b"application/json; charset=utf-8"
        body = messages[-1]["body"]
        assert body.endswith(b"}\n")
        assert json.loads(body)["data"][0]["id"] == "qwen"
        messages = await call(app, {"model": "qwen", "prompt": "x", "n": 2}, "/v1/completions")
        assert messages[0]["status"] == 400
    asyncio.run(run())
