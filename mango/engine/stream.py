"""Incremental output with explicit text replacement offsets."""

from __future__ import annotations

from dataclasses import asdict, dataclass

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
