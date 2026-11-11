"""A deterministic scheduler contract used by the first engine prototype."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable
from itertools import chain

from mango.control.request import Request, RequestStatus

_ALLOWED_TRANSITIONS: dict[RequestStatus, frozenset[RequestStatus]] = {
    RequestStatus.WAITING: frozenset({RequestStatus.PREFILLING, RequestStatus.CANCELLED, RequestStatus.FAILED}),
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
    interfaces. Queueing stays deterministic for correctness tests and benchmark
    reproducibility. Active work and bounded completed-result history are separate.
    """

    def __init__(self, *, max_completed_requests: int = 128) -> None:
        if max_completed_requests <= 0:
            raise ValueError("max_completed_requests must be positive")
        self.max_completed_requests = max_completed_requests
        self._completed: OrderedDict[str, Request] = OrderedDict()
        self._requests: dict[str, Request] = {}
        self._waiting: deque[str] = deque()

    def submit(self, request: Request) -> None:
        if request.status != RequestStatus.WAITING:
            raise ValueError("submitted request must be waiting")
        if request.request_id in self._requests or request.request_id in self._completed:
            raise ValueError(f"duplicate request_id: {request.request_id}")
        self._requests[request.request_id] = request
        self._waiting.append(request.request_id)

    def get(self, request_id: str) -> Request:
        try:
            return self._requests.get(request_id) or self._completed[request_id]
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
        if request.is_finished:
            self._requests.pop(request_id)
            if request_id in self._waiting:
                self._waiting.remove(request_id)
            self._completed[request_id] = request
            while len(self._completed) > self.max_completed_requests:
                self._completed.popitem(last=False)
        return request

    def all_requests(self) -> Iterable[Request]:
        return chain(self._completed.values(), self._requests.values())

    def active_requests(self) -> Iterable[Request]:
        """Only requests which still need control-plane work."""
        return self._requests.values()

    def get_active(self, request_id: str) -> Request | None:
        return self._requests.get(request_id)

    @property
    def active_count(self) -> int:
        return len(self._requests)

    @property
    def completed_count(self) -> int:
        return len(self._completed)

    def release(self, request_id: str) -> None:
        """Forget a completed result after the caller has consumed it."""
        request = self.get(request_id)
        if not request.is_finished:
            raise ValueError("cannot release an unfinished request")
        del self._completed[request_id]

    def __len__(self) -> int:
        return len(self._requests) + len(self._completed)
