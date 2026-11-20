"""Deterministic data-parallel request routing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from mango.distributed.process_group import ParallelState


@dataclass(frozen=True, slots=True)
class RoutedRequest:
    request_id: str
    data_rank: int


class DataParallelRouter:
    """Assign requests to replicas without coupling routing to Scheduler."""

    def __init__(self, state: ParallelState) -> None:
        self.state = state
        self._next_rank = 0

    def route(self, request_id: str) -> RoutedRequest:
        if self.state.dp_size == 1:
            return RoutedRequest(request_id, self.state.data_rank)
        digest = hashlib.blake2b(request_id.encode(), digest_size=8).digest()
        rank = int.from_bytes(digest, "big") % self.state.dp_size
        return RoutedRequest(request_id, rank)

    def route_round_robin(self, request_id: str) -> RoutedRequest:
        rank = self._next_rank % self.state.dp_size
        self._next_rank += 1
        return RoutedRequest(request_id, rank)
