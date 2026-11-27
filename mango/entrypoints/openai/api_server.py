"""OpenAI-compatible text endpoints backed by AsyncEngine."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from mango.control.request import RequestStatus
from mango.distributed.errors import ReplicaUnavailable, RequestCapacityExceeded
from mango.entrypoints.openai.protocol import (
    CHAT_FIELDS,
    COMPLETION_FIELDS,
    ProtocolError,
    TextRequest,
    validate_single_candidate,
)


@dataclass(slots=True)
class _VisibleText:
    raw: str = ""
    visible: str = ""

    def update(self, text: str, *, include_thinking: bool) -> str:
        self.raw = text
        if include_thinking:
            self.visible = text
            return text
        value = text
        while "<think>" in value:
            start = value.find("<think>")
            end = value.find("</think>", start + 7)
            if end < 0:
                value = value[:start]
                break
            value = value[:start] + value[end + 8 :]
        self.visible = value
        return value


def _sse(data: Any) -> bytes:
    return f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n".encode()


def _done() -> bytes:
    return b"data: [DONE]\n\n"


class OpenAIService:
    """Protocol adapter; model execution remains owned by AsyncEngine."""

    def __init__(self, engine, *, model_name: str, stats=None):
        self.engine = engine
        self.model_name = model_name
        self.stats = stats

    @staticmethod
    def error_payload(exc: ProtocolError | Exception) -> tuple[dict, int]:
        if isinstance(exc, ProtocolError):
            typ, param, code, status = "invalid_request_error", exc.param, exc.code, exc.status
            message = str(exc)
        else:
            status = 500
            if isinstance(exc, ReplicaUnavailable):
                status = 503
            elif isinstance(exc, RequestCapacityExceeded):
                status = 429
            typ, param, code = "server_error", None, None
            message = str(exc) or "internal server error"
        error = {"message": message, "type": typ}
        if param is not None:
            error["param"] = param
        if code is not None:
            error["code"] = code
        return {"error": error}, status

    async def _json(self, send, status, payload, *, trailing_newline=False):
        body = json.dumps(payload, ensure_ascii=False).encode()
        if trailing_newline:
            body += b"\n"
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json; charset=utf-8")],})
        await send({"type": "http.response.body",
                    "body": body, "more_body": False})

    async def _read(self, receive, limit=65536):
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                raise ConnectionError("client disconnected")
            body.extend(event.get("body", b""))
            if len(body) > limit:
                raise ProtocolError("request body too large", code="request_too_large", status=413)
            if not event.get("more_body", False):
                break
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ProtocolError("invalid JSON body", code="invalid_json") from exc

    @staticmethod
    def _token_stop(tokens, stop_ids):
        for index, token_id in enumerate(tokens):
            if token_id in stop_ids:
                return index
        return None

    async def _visible_tokens(self, tokens, request):
        value = await self.engine.decode_tokens(tokens)
        return _VisibleText().update(value, include_thinking=request.thinking is not False)

    def _base(self, request_id, created):
        return {"id": request_id, "object": "chat.completion", "created": created,
                "model": self.model_name, "system_fingerprint": None}

    def _completion_base(self, request_id, created):
        return {"id": request_id, "object": "text_completion", "created": created,
                "model": self.model_name, "system_fingerprint": None}

    async def __call__(self, scope, receive, send):
        path, method = scope["path"], scope["method"]
        if method == "GET" and path == "/v1/models":
            now = int(time.time())
            await self._json(send, 200, {"object": "list", "data": [{
                "id": self.model_name, "object": "model", "created": now,
                "owned_by": "mango-infer",
            }]}, trailing_newline=True)
            return
        if method != "POST" or path not in {"/v1/chat/completions", "/v1/completions"}:
            body, status = self.error_payload(ProtocolError("unknown endpoint"))
            await self._json(send, status, body)
            return
        try:
            payload = await self._read(receive)
            if path.endswith("/chat/completions"):
                request, messages, token_ids, prompt_text = await self._parse_chat(payload)
            else:
                request, token_ids, prompt_text = await self._parse_completion(payload)
                messages = None
            validate_single_candidate(payload)
        except ConnectionError:
            return
        except (ProtocolError, ReplicaUnavailable, TypeError, KeyError) as exc:
            body, status = self.error_payload(exc)
            await self._json(send, status, body)
            return
        request_id = ("chatcmpl-" if messages is not None else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())

        async def produce():
            if self.stats is not None:
                await self.stats.begin(request_id, kind="chat" if messages is not None else "completion",
                                       prompt_tokens=len(token_ids))
            try:
                stream = await self.engine.submit_tokens(token_ids, prompt=prompt_text,
                                                         sampling_params=request.sampling())
            except (RuntimeError, ValueError) as exc:
                if self.stats is not None:
                    await self.stats.finish(request_id, status="rejected", error=str(exc))
                body, status = self.error_payload(exc)
                await self._json(send, status, body)
                return
            try:
                if request.stream:
                    await self._stream(send, stream, request, request_id, created, messages is not None)
                else:
                    await self._complete(send, stream, request, request_id, created, messages is not None)
            finally:
                await stream.aclose()

        producer = asyncio.create_task(produce())
        disconnected = asyncio.create_task(self._watch_disconnect(receive))
        try:
            done, _ = await asyncio.wait((producer, disconnected), return_when=asyncio.FIRST_COMPLETED)
            if producer in done:
                await producer
        finally:
            disconnected.cancel()
            with suppress(asyncio.CancelledError):
                await disconnected
            if not producer.done():
                producer.cancel()
            with suppress(asyncio.CancelledError):
                await producer
            if self.stats is not None:
                await self.stats.finish(request_id, status="cancelled", error="connection closed")

    async def _parse_chat(self, payload):
        request = TextRequest.parse(payload, model=self.model_name, allowed=CHAT_FIELDS)
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ProtocolError("messages must be a non-empty array", param="messages")
        normalized = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or set(message) - {"role", "content", "name"}:
                raise ProtocolError("each message must contain role and content", param=f"messages[{index}]")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise ProtocolError("messages support system, user and assistant text only",
                                    param=f"messages[{index}]")
            normalized.append({"role": role, "content": content})
        template_kwargs = {}
        if request.thinking is not None:
            template_kwargs["enable_thinking"] = request.thinking
        token_ids = await self.engine.encode_chat(normalized, **template_kwargs)
        return request, normalized, token_ids, "\n".join(f"{m['role']}: {m['content']}" for m in normalized)

    async def _parse_completion(self, payload):
        request = TextRequest.parse(payload, model=self.model_name, allowed=COMPLETION_FIELDS)
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ProtocolError("prompt must be a non-empty string", param="prompt")
        return request, await self.engine.encode_text(prompt), prompt

    async def _complete(self, send, stream, request, request_id, created, is_chat):
        tokens, text, terminal = [], "", None
        visible = _VisibleText()
        try:
            async for chunk in stream:
                tokens[chunk.token_offset:] = chunk.token_ids
                if self.stats is not None:
                    await self.stats.observe(request_id, token_count=len(tokens),
                                             prompt_tokens=chunk.prompt_token_count)
                text = text[:chunk.text_offset] + chunk.delta_text
                value = visible.update(text, include_thinking=request.thinking is not False)
                terminal = chunk
            if terminal is None:
                raise RuntimeError("generation ended without a terminal event")
            if terminal.status != RequestStatus.FINISHED:
                error, status = self._terminal_error(terminal)
                if self.stats is not None:
                    await self.stats.finish(request_id, status=terminal.status.value, error=terminal.error)
                await self._json(send, status, error)
                return
            token_stop = self._token_stop(tokens, request.stop_token_ids)
            if token_stop is not None:
                tokens = tokens[:token_stop]
                value = await self._visible_tokens(tokens, request)
                terminal_reason = "stop"
            else:
                stop_at = self._stop_at(value, request.stop)
                if stop_at is not None:
                    value, terminal_reason = value[:stop_at], "stop"
                else:
                    terminal_reason = terminal.finish_reason or "length"
            usage = {"prompt_tokens": terminal.prompt_token_count,
                     "completion_tokens": len(tokens), "total_tokens": terminal.prompt_token_count + len(tokens)}
            if is_chat:
                result = self._base(request_id, created)
                result.update({"choices": [{"index": 0, "message": {"role": "assistant", "content": value},
                                             "finish_reason": terminal_reason}], "usage": usage})
            else:
                result = self._completion_base(request_id, created)
                result.update({"choices": [{"index": 0, "text": value, "logprobs": None, "finish_reason": terminal_reason}], "usage": usage})
            await self._json(send, 200, result)
            if self.stats is not None:
                await self.stats.finish(request_id, status="finished", finish_reason=terminal_reason)
        finally:
            await stream.aclose()
            if self.stats is not None and (terminal is None or not terminal.finished):
                await self.stats.finish(request_id, status="cancelled", error="stream closed before terminal event")

    @staticmethod
    def _terminal_error(chunk):
        status = {
            RequestStatus.REJECTED: 400,
            RequestStatus.TIMED_OUT: 504,
            RequestStatus.CANCELLED: 503,
        }.get(chunk.status, 503 if chunk.finish_reason == "replica_unavailable" else 500)
        return {"error": {"message": chunk.error or chunk.status.value, "type": chunk.status.value}}, status

    async def _stream(self, send, stream, request, request_id, created, is_chat):
        headers = [(b"content-type", b"text/event-stream; charset=utf-8"),
                   (b"cache-control", b"no-cache"), (b"connection", b"keep-alive")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await self._send_chunks(send, stream, request, request_id, created, is_chat, _VisibleText(), "")

    async def _send_chunks(self, send, stream, request, request_id, created, is_chat, visible, sent):
        tokens, last_text, stop_reason, terminal = [], "", None, None
        max_stop = max((len(item) for item in request.stop), default=0)
        try:
            async for chunk in stream:
                tokens[chunk.token_offset:] = chunk.token_ids
                if self.stats is not None:
                    await self.stats.observe(request_id, token_count=len(tokens),
                                             prompt_tokens=chunk.prompt_token_count)
                if chunk.finished and chunk.status != RequestStatus.FINISHED:
                    error, _ = self._terminal_error(chunk)
                    await send({"type": "http.response.body", "body": _sse(error), "more_body": True})
                    await send({"type": "http.response.body", "body": _done(), "more_body": False})
                    if self.stats is not None:
                        await self.stats.finish(request_id, status=chunk.status.value, error=chunk.error)
                    return
                full = last_text[:chunk.text_offset] + chunk.delta_text
                last_text = full
                value = visible.update(full, include_thinking=request.thinking is not False)
                token_stop = self._token_stop(tokens, request.stop_token_ids)
                stop_at = self._stop_at(value, request.stop)
                if token_stop is not None:
                    tokens = tokens[:token_stop]
                    value = await self._visible_tokens(tokens, request)
                    stop_reason = "stop"
                    terminal = chunk
                elif stop_at is not None:
                    value, stop_reason = value[:stop_at], "stop"
                    terminal = chunk
                if terminal is not None:
                    emit_text = value
                elif max_stop:
                    safe = max(0, len(value) - max_stop + 1)
                    emit_text = value[:safe]
                else:
                    emit_text = value
                delta = emit_text.removeprefix(sent)
                if delta or not sent:
                    choice = {"index": 0, "delta": ({"role": "assistant"} if not sent else {})}
                    choice["delta"]["content"] = delta
                    choice["finish_reason"] = None
                    await send({"type": "http.response.body", "body": _sse(
                        self._chunk(request_id, created, is_chat, choice)), "more_body": True})
                    sent = emit_text
                if terminal is not None or chunk.finished:
                    terminal = terminal or chunk
                    reason = stop_reason or chunk.finish_reason or "length"
                    if terminal is not None and sent != value:
                        await send({"type": "http.response.body", "body": _sse(
                            self._chunk(request_id, created, is_chat,
                                       {"index": 0, "delta": {"content": value[len(sent):]},
                                        "finish_reason": None})), "more_body": True})
                        sent = value
                    usage = {"prompt_tokens": chunk.prompt_token_count,
                             "completion_tokens": len(tokens),
                             "total_tokens": chunk.prompt_token_count + len(tokens)}
                    choice = {"index": 0, "delta": {}, "finish_reason": reason}
                    final = self._chunk(request_id, created, is_chat, choice)
                    if request.stream_options and request.stream_options.get("include_usage"):
                        final["usage"] = usage
                    await send({"type": "http.response.body", "body": _sse(final), "more_body": True})
                    await send({"type": "http.response.body", "body": _done(), "more_body": False})
                    if self.stats is not None:
                        await self.stats.finish(request_id, status="finished", finish_reason=reason)
                    return
        except Exception as exc:  # noqa: BLE001 - convert stream failures to SSE errors
            body, _ = self.error_payload(exc)
            await send({"type": "http.response.body", "body": _sse(body), "more_body": True})
            await send({"type": "http.response.body", "body": _done(), "more_body": False})
            if self.stats is not None:
                await self.stats.finish(request_id, status="failed", error=str(exc))

    @staticmethod
    async def _watch_disconnect(receive):
        while True:
            if (await receive())["type"] == "http.disconnect":
                return

    @staticmethod
    def _stop_at(text, stops):
        positions = [text.find(stop) for stop in stops if text.find(stop) >= 0]
        return min(positions) if positions else None

    def _chunk(self, request_id, created, is_chat, choice):
        result = {"id": request_id, "object": "chat.completion.chunk" if is_chat else "text_completion.chunk",
                  "created": created, "model": self.model_name, "choices": [choice]}
        return result
