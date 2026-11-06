"""Configuration shared by engine entry points."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EngineArgs:
    model: str
    device: str = "cuda"
    dtype: str = "auto"
    max_batch_size: int = 1

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
