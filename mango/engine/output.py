"""Engine output types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    request_id: str
    text: str
    token_ids: tuple[int, ...] = ()
