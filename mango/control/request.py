"""Request objects and lifecycle states for the control plane."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import StrEnum

from mango.sampling import SamplingParams, resolve_sampling


class RequestValidationError(ValueError):
    """Invalid request data detected before Runtime admission mutates state."""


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
    TIMED_OUT = "timed_out"
    REJECTED = "rejected"


@dataclass(slots=True)
class Request:
    """A single generation request tracked by the control plane."""

    request_id: str
    prompt: str
    max_new_tokens: int | None = None
    temperature: float | None = None
    status: RequestStatus = RequestStatus.WAITING
    prompt_token_ids: tuple[int, ...] = ()
    generated_token_ids: list[int] = field(default_factory=list)
    error: str | None = None
    priority: int = 0
    deadline: float | None = None
    max_wait_seconds: float | None = None
    submitted_at: float = field(default_factory=time.perf_counter)

    finish_reason: str | None = None
    sampling_params: SamplingParams | None = None

    def __post_init__(self) -> None:
        self.sampling_params = resolve_sampling(
            self.sampling_params, max_new_tokens=self.max_new_tokens, temperature=self.temperature
        )
        self.max_new_tokens = self.sampling_params.max_new_tokens
        self.temperature = self.sampling_params.temperature
        if self.deadline is not None and not math.isfinite(self.deadline):
            raise ValueError("deadline must be finite")
        if self.max_wait_seconds is not None and (
            not math.isfinite(self.max_wait_seconds) or self.max_wait_seconds <= 0
        ):
            raise ValueError("max_wait_seconds must be finite and positive")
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
            RequestStatus.TIMED_OUT,
            RequestStatus.REJECTED,
        }
