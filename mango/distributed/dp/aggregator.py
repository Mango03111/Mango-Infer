"""Result aggregation contracts for data-parallel replicas."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReplicaResult:
    request_id: str
    data_rank: int
    token_ids: tuple[int, ...]
    finish_reason: str | None = None
    error: str | None = None


class ResultAggregator:
    """Collect one terminal result for each routed request."""

    def __init__(self) -> None:
        self._results: dict[str, ReplicaResult] = {}

    def add(self, result: ReplicaResult) -> ReplicaResult:
        previous = self._results.get(result.request_id)
        if previous is not None and previous != result:
            raise ValueError(f"duplicate result for request {result.request_id}")
        self._results[result.request_id] = result
        return result

    def get(self, request_id: str) -> ReplicaResult:
        return self._results[request_id]

    def pop(self, request_id: str) -> ReplicaResult:
        return self._results.pop(request_id)

    def __len__(self) -> int:
        return len(self._results)
