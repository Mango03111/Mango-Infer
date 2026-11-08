"""Continuous batching primitives independent of a model backend."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class BatchRequest:
    request_id: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    generated_ids: list[int] = field(default_factory=list)
    finished: bool = False

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if not self.input_ids:
            raise ValueError("input_ids must not be empty")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

    @property
    def total_tokens(self) -> int:
        return len(self.input_ids) + len(self.generated_ids)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_new_tokens - len(self.generated_ids))


class ContinuousBatcher:
    """Admits waiting requests while retaining unfinished active requests."""

    def __init__(self, max_batch_size: int = 1, max_num_batched_tokens: int = 4096) -> None:
        if max_batch_size <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("batch limits must be positive")
        self.max_batch_size = max_batch_size
        self.max_num_batched_tokens = max_num_batched_tokens
        self._waiting: deque[BatchRequest] = deque()
        self._active: dict[str, BatchRequest] = {}

    def add(self, request: BatchRequest) -> None:
        if request.request_id in self._active or any(
            item.request_id == request.request_id for item in self._waiting
        ):
            raise ValueError(f"duplicate request_id: {request.request_id}")
        self._waiting.append(request)

    def schedule(self) -> tuple[BatchRequest, ...]:
        batch = [request for request in self._active.values() if not request.finished]
        token_budget = sum(request.total_tokens for request in batch)
        while self._waiting and len(batch) < self.max_batch_size:
            candidate = self._waiting[0]
            if batch and token_budget + candidate.total_tokens > self.max_num_batched_tokens:
                break
            self._waiting.popleft()
            self._active[candidate.request_id] = candidate
            batch.append(candidate)
            token_budget += candidate.total_tokens
        return tuple(batch)

    def mark_token(self, request_id: str, token_id: int, *, finished: bool = False) -> None:
        try:
            request = self._active[request_id]
        except KeyError as exc:
            raise KeyError(f"unknown active request: {request_id}") from exc
        request.generated_ids.append(int(token_id))
        request.finished = finished or not request.remaining_tokens

    def remove_finished(self) -> tuple[BatchRequest, ...]:
        finished = tuple(request for request in self._active.values() if request.finished)
        for request in finished:
            del self._active[request.request_id]
        return finished

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)
