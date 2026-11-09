"""A deterministic scheduler contract used by the first engine prototype."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from mango.control.request import Request, RequestStatus

_ALLOWED_TRANSITIONS: dict[RequestStatus, frozenset[RequestStatus]] = {
    RequestStatus.WAITING: frozenset({RequestStatus.PREFILLING, RequestStatus.CANCELLED}),
    RequestStatus.PREFILLING: frozenset({RequestStatus.KV_READY, RequestStatus.FAILED, RequestStatus.CANCELLED}),
    RequestStatus.KV_READY: frozenset({RequestStatus.TRANSFERRING, RequestStatus.DECODE_READY, RequestStatus.CANCELLED, RequestStatus.FAILED}),
    RequestStatus.TRANSFERRING: frozenset({RequestStatus.DECODE_READY, RequestStatus.FAILED, RequestStatus.CANCELLED}),
    RequestStatus.DECODE_READY: frozenset({RequestStatus.DECODING, RequestStatus.CANCELLED, RequestStatus.FAILED}),
    RequestStatus.DECODING: frozenset({RequestStatus.DECODING, RequestStatus.FINISHED, RequestStatus.FAILED, RequestStatus.CANCELLED}),
    RequestStatus.FINISHED: frozenset(),
    RequestStatus.FAILED: frozenset(),
    RequestStatus.CANCELLED: frozenset(),
}


class Scheduler:
    """FIFO request scheduler with explicit lifecycle transitions.

    Policy decisions can be added later without changing the request or engine
    interfaces. The initial implementation deliberately keeps queueing
    deterministic for correctness tests and benchmark reproducibility.
    """

    def __init__(self) -> None:
        self._requests: dict[str, Request] = {}
        self._waiting: deque[str] = deque()

    def submit(self, request: Request) -> None:
        if request.request_id in self._requests:
            raise ValueError(f"duplicate request_id: {request.request_id}")
        self._requests[request.request_id] = request
        self._waiting.append(request.request_id)

    def get(self, request_id: str) -> Request:
        try:
            return self._requests[request_id]
        except KeyError as exc:
            raise KeyError(f"unknown request_id: {request_id}") from exc

    def pop_waiting(self) -> Request | None:
        while self._waiting:
            request = self.get(self._waiting.popleft())
            if request.status == RequestStatus.WAITING:
                return request
        return None

    def transition(self, request_id: str, status: RequestStatus) -> Request:
        request = self.get(request_id)
        if status not in _ALLOWED_TRANSITIONS[request.status]:
            raise ValueError(f"invalid transition: {request.status} -> {status}")
        request.status = status
        return request

    def all_requests(self) -> Iterable[Request]:
        return self._requests.values()

    def __len__(self) -> int:
        return len(self._requests)
