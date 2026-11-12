"""Logical KV-cache block metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class KVBlockState(StrEnum):
    FREE = "free"
    ALLOCATED = "allocated"
    READY = "ready"
    CACHED = "cached"
    TRANSFERRING = "transferring"


@dataclass(slots=True)
class KVBlock:
    block_id: int
    token_start: int
    token_end: int
    owner: str | None = None
    location: str = "local"
    state: KVBlockState = KVBlockState.FREE
    version: int = 0
    checksum: str | None = None
    ref_count: int = 0

    def __post_init__(self) -> None:
        if self.block_id < 0:
            raise ValueError("block_id must be non-negative")
        if self.token_start < 0 or self.token_end <= self.token_start:
            raise ValueError("token range must be non-empty and non-negative")

    @property
    def token_count(self) -> int:
        return self.token_end - self.token_start
