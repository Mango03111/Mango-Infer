"""Versioned NDJSON transport and text rendering, separate from engine state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mango.engine.stream import StreamOutput


@dataclass(frozen=True, slots=True)
class StreamOptions:
    format: str = "delta"
    interval: int = 1

    def __post_init__(self):
        if self.format not in ("delta", "legacy"):
            raise ValueError("stream format must be 'delta' or 'legacy'")
        if type(self.interval) is not int or self.interval < 1:
            raise ValueError("stream interval must be a positive integer")

    @property
    def version(self):
        return 1 if self.format == "legacy" else 2


def stream_payload(chunk: StreamOutput, *, format: str = "delta") -> dict:
    if format == "legacy":
        return chunk.to_dict()
    if format != "delta":
        raise ValueError("unknown stream format")
    return {
        "version": 2,
        "request_id": chunk.request_id,
        "token_ids": chunk.token_ids,
        "token_offset": chunk.token_offset,
        "delta_text": chunk.delta_text,
        "text_offset": chunk.text_offset,
        "prompt_token_count": chunk.prompt_token_count,
        "status": chunk.status,
        "finished": chunk.finished,
        "finish_reason": chunk.finish_reason,
        "error": chunk.error,
    }


def encode_event(chunk: StreamOutput, *, format: str = "delta") -> str:
    # Legacy preserves the previous field layout and JSON whitespace as well.
    separators = None if format == "legacy" else (",", ":")
    return json.dumps(
        stream_payload(chunk, format=format), ensure_ascii=False, separators=separators
    ) + "\n"


class StreamAccumulator:
    """Reconstruct both protocol versions, including slow-consumer resets."""

    def __init__(self):
        self.request_id = None
        self.token_ids = []
        self.text = ""
        self.finished = False

    def update(self, event: dict) -> str:
        if self.finished:
            raise ValueError("event after terminal output")
        version = event.get("version", 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError("unsupported stream version")
        request_id = event["request_id"]
        if self.request_id is not None and request_id != self.request_id:
            raise ValueError("stream request_id changed")
        token_offset, text_offset = event["token_offset"], event["text_offset"]
        if type(token_offset) is not int or not 0 <= token_offset <= len(self.token_ids):
            raise ValueError("non-contiguous token offset")
        if type(text_offset) is not int or not 0 <= text_offset <= len(self.text):
            raise ValueError("non-contiguous text offset")
        text = self.text[:text_offset] + event["delta_text"]
        if version == 1 and event["text"] != text:
            raise ValueError("legacy snapshot disagrees with text offsets")
        self.request_id = request_id
        self.token_ids[token_offset:] = event["token_ids"]
        self.text = text
        self.finished = event["finished"]
        return text


class TextRewriteError(ValueError):
    """An append-only output cannot apply a tokenizer text replacement."""


class TextRenderer:
    """Append readable text; a TTY can redraw if a tokenizer rewrites history.

    Pipes cannot undo bytes. Refuse a non-append rewrite there instead of silently
    duplicating text; offset-aware JSONL is the lossless alternative. ANSI cursor
    save/restore assumes this renderer is the only stdout writer while active.
    """

    def __init__(self, output):
        self.output = output
        self.text = ""
        self.tty = output.isatty()
        self.started = False
        self.finished = False

    def update(self, text: str, *, finished: bool = False):
        if self.finished:
            return
        if not text.startswith(self.text) and not self.tty:
            raise TextRewriteError(
                "tokenizer rewrote emitted text; use --stream-format jsonl for pipes"
            )
        if not self.started and self.tty:
            self.output.write("\x1b[s")
        if text.startswith(self.text):
            self.output.write(text[len(self.text) :])
        else:
            self.output.write("\x1b[u\x1b[J" + text)
        if finished:
            self.output.write("\n")
        self.output.flush()
        self.text = text
        self.started = True
        self.finished = finished
