"""Engine output types."""

from __future__ import annotations

from dataclasses import dataclass

from mango.control.request import RequestStatus


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    """Decoded result returned by a completed Engine request."""

    request_id: str
    text: str
    token_ids: tuple[int, ...] = ()
    prompt_token_count: int = 0
    status: RequestStatus = RequestStatus.FINISHED
    finish_reason: str | None = None
    error: str | None = None
