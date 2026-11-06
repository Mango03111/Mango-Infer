"""Metadata used to identify a KV-cache transfer."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class KVTransferMetadata:
    request_id: str
    block_ids: tuple[int, ...]
    source: str
    destination: str
    bytes: int
    priority: int = 0
    deadline_ns: int | None = None

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not self.block_ids:
            raise ValueError("block_ids must not be empty")
        if self.bytes <= 0:
            raise ValueError("bytes must be positive")
