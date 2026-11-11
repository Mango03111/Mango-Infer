"""Request objects and lifecycle states for the control plane."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum


class RequestStatus(StrEnum):
    """States shared by the scheduler and the PD coordinator."""

    WAITING = "waiting"
    PREFILLING = "prefilling"
    KV_READY = "kv_ready"
    TRANSFERRING = "transferring"
    DECODE_READY = "decode_ready"
    DECODING = "decoding"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class Request:
    """A single generation request tracked by the control plane."""

    request_id: str
    prompt: str
    max_new_tokens: int = 16
    temperature: float = 0.0
    status: RequestStatus = RequestStatus.WAITING
    prompt_token_ids: tuple[int, ...] = ()
    generated_token_ids: list[int] = field(default_factory=list)
    error: str | None = None
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.priority, int):
            raise TypeError("priority must be an integer")
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not self.prompt:
            raise ValueError("prompt must not be empty")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and non-negative")

    @property
    def is_finished(self) -> bool:
        return self.status in {
            RequestStatus.FINISHED,
            RequestStatus.FAILED,
            RequestStatus.CANCELLED,
        }
