"""Validated protocol models for the supported text API subset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ProtocolError(ValueError):
    def __init__(self, message: str, *, param: str | None = None, code: str | None = None,
                 status: int = 400):
        super().__init__(message)
        self.param, self.code, self.status = param, code, status


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{name} must be a number", param=name)
    return value


def parse_stop(value) -> tuple[str, ...]:
    if value is None:
        return ()
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values or len(values) > 4:
        raise ProtocolError("stop must be a string or an array of at most 4 strings", param="stop")
    if any(not isinstance(item, str) or not item for item in values):
        raise ProtocolError("stop entries must be non-empty strings", param="stop")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class TextRequest:
    model: str
    stream: bool
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    stop: tuple[str, ...]
    stop_token_ids: tuple[int, ...]
    seed: int | None
    thinking: bool | None
    stream_options: dict[str, Any] | None

    @classmethod
    def parse(cls, payload: Any, *, model: str, allowed: set[str], default_tokens=16):
        if not isinstance(payload, dict):
            raise ProtocolError("request body must be an object")
        unknown = set(payload) - allowed
        if unknown:
            field = min(unknown)
            raise ProtocolError(f"unsupported field: {field}", param=field)
        requested_model = payload.get("model")
        if not isinstance(requested_model, str) or requested_model != model:
            raise ProtocolError("model does not match this server", param="model", code="model_not_found", status=404)
        stream = payload.get("stream", False)
        if type(stream) is not bool:
            raise ProtocolError("stream must be a boolean", param="stream")
        if "max_tokens" in payload and "max_completion_tokens" in payload and payload["max_tokens"] != payload["max_completion_tokens"]:
            raise ProtocolError("max_tokens and max_completion_tokens conflict", param="max_tokens")
        max_tokens = payload.get("max_completion_tokens", payload.get("max_tokens", default_tokens))
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ProtocolError("max_tokens must be a positive integer", param="max_tokens")
        temperature = _number(payload.get("temperature", 0.0), "temperature")
        top_p = _number(payload.get("top_p", 1.0), "top_p")
        if temperature < 0 or not 0 < top_p <= 1:
            raise ProtocolError("temperature must be non-negative and top_p in (0,1]", param="temperature")
        top_k = payload.get("top_k", 0)
        if type(top_k) is not int or top_k < 0:
            raise ProtocolError("top_k must be a non-negative integer", param="top_k")
        token_stops = payload.get("stop_token_ids", [])
        if not isinstance(token_stops, list) or any(type(item) is not int or item < 0 for item in token_stops):
            raise ProtocolError("stop_token_ids must be an array of non-negative integers", param="stop_token_ids")
        if len(token_stops) > 32:
            raise ProtocolError("stop_token_ids has too many entries", param="stop_token_ids")
        seed = payload.get("seed")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ProtocolError("seed must be a non-negative integer", param="seed")
        thinking = payload.get("thinking")
        if thinking is not None and type(thinking) is not bool:
            raise ProtocolError("thinking must be a boolean", param="thinking")
        stream_options = payload.get("stream_options")
        if stream_options is not None:
            if not isinstance(stream_options, dict):
                raise ProtocolError("stream_options must be an object", param="stream_options")
            unknown_options = set(stream_options) - {"include_usage"}
            if unknown_options:
                field = min(unknown_options)
                raise ProtocolError(f"unsupported stream option: {field}", param=f"stream_options.{field}")
            if "include_usage" in stream_options and type(stream_options["include_usage"]) is not bool:
                raise ProtocolError("include_usage must be a boolean", param="stream_options.include_usage")
        return cls(model, stream, max_tokens, float(temperature), float(top_p), top_k,
                   parse_stop(payload.get("stop")), tuple(token_stops), seed, thinking, stream_options)

    def sampling(self):
        from mango.sampling import SamplingParams
        return SamplingParams(self.max_new_tokens, self.temperature, self.top_k, self.top_p,
                              0.0, False, self.seed)


CHAT_FIELDS = {"model", "messages", "stream", "stream_options", "max_tokens",
               "max_completion_tokens", "temperature", "top_p", "top_k", "stop", "stop_token_ids", "seed",
               "thinking", "n", "tools", "tool_choice", "response_format", "user"}
COMPLETION_FIELDS = {"model", "prompt", "stream", "stream_options", "max_tokens",
                     "max_completion_tokens", "temperature", "top_p", "top_k", "stop", "stop_token_ids", "seed",
                     "n", "logprobs", "echo", "suffix", "user"}


def validate_single_candidate(payload):
    if payload.get("n", 1) != 1:
        raise ProtocolError("only n=1 is supported", param="n")
    for key in ("tools", "tool_choice", "response_format", "logprobs", "echo", "suffix"):
        if payload.get(key) not in (None, False):
            raise ProtocolError(f"{key} is not supported", param=key)
