"""Incremental output with explicit text replacement offsets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from mango.control.request import Request, RequestStatus


@dataclass(frozen=True, slots=True)
class StreamOutput:
    """One update; replace previous text[text_offset:] with delta_text.

    Token IDs contain only new tokens, while text is the complete decoded
    generation. A terminal update may have no tokens and is emitted once.
    """

    request_id: str
    token_ids: tuple[int, ...]
    token_offset: int
    text: str
    delta_text: str
    text_offset: int
    prompt_token_count: int
    status: RequestStatus
    finished: bool
    finish_reason: str | None = None
    error: str | None = None

    def to_dict(self):
        return asdict(self)


class StreamState:
    def __init__(self, request: Request):
        self.request = request
        self.cursor = 0
        self.text = ""
        self.finished = False

    def update(self, engine) -> StreamOutput | None:
        req = self.request
        if self.finished or (len(req.generated_token_ids) == self.cursor and not req.is_finished):
            return None
        tokens = tuple(req.generated_token_ids[self.cursor :])
        text = engine._decode(req.generated_token_ids)
        if not req.is_finished:
            # Byte fallback tokenizers may end an incomplete character in U+FFFD.
            # Delay it until more bytes arrive; terminal decoding stays exact.
            text = text.rstrip("\ufffd")
        offset = 0
        for old, new in zip(self.text, text):
            if old != new:
                break
            offset += 1
        reason = getattr(req, "finish_reason", None)
        chunk = StreamOutput(
            req.request_id,
            tokens,
            self.cursor,
            text,
            text[offset:],
            offset,
            len(req.prompt_token_ids),
            req.status,
            req.is_finished,
            reason,
            req.error,
        )
        self.cursor = len(req.generated_token_ids)
        self.text = text
        self.finished = req.is_finished
        return chunk


class StreamCoalescer:
    """Combine output tokens without delaying the first update or terminal event.

    This adapter consumes internal events promptly. It reduces serialization and
    writes, but does not change model scheduling or tokenizer decode frequency.
    A reset snapshot always flushes immediately, preserving replacement offsets.
    """

    def __init__(self, interval: int = 1):
        if type(interval) is not int or interval < 1:
            raise ValueError("stream interval must be a positive integer")
        self.interval = interval
        self._tokens = []
        self._cursor = 0
        self._text = ""
        self._pending_offset = 0
        self._emitted = False
        self._finished = False

    def push(self, chunk: StreamOutput) -> StreamOutput | None:
        if self._finished:
            return None
        if self.interval == 1:
            self._finished = chunk.finished
            return chunk
        reset = chunk.token_offset < len(self._tokens)
        self._tokens[chunk.token_offset :] = chunk.token_ids
        self._pending_offset = min(self._pending_offset, chunk.token_offset)
        rewrite = not chunk.text.startswith(self._text)
        if (
            self._emitted
            and not chunk.finished
            and not reset
            and not rewrite
            and len(self._tokens) - self._cursor < self.interval
        ):
            return None
        offset = 0
        for old, new in zip(self._text, chunk.text):
            if old != new:
                break
            offset += 1
        if reset:
            offset = min(offset, chunk.text_offset)
        result = replace(
            chunk,
            token_ids=tuple(self._tokens[self._pending_offset :]),
            token_offset=self._pending_offset,
            delta_text=chunk.text[offset:],
            text_offset=offset,
        )
        self._text = chunk.text
        self._cursor = self._pending_offset = len(self._tokens)
        self._emitted = True
        self._finished = chunk.finished
        return result
