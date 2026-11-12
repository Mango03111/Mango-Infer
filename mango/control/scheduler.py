"""Request lifecycle and replaceable CPU scheduling policies."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterable
from itertools import chain

from mango.control.plan import SchedulePlan, SchedulingSnapshot
from mango.control.policy import FIFOPolicy, SchedulingPolicy
from mango.control.request import Request, RequestStatus

_ALLOWED_TRANSITIONS: dict[RequestStatus, frozenset[RequestStatus]] = {
    RequestStatus.WAITING: frozenset(
        {RequestStatus.PREFILLING, RequestStatus.CANCELLED, RequestStatus.FAILED}
    ),
    RequestStatus.PREFILLING: frozenset(
        {RequestStatus.KV_READY, RequestStatus.FAILED, RequestStatus.CANCELLED}
    ),
    RequestStatus.KV_READY: frozenset(
        {
            RequestStatus.TRANSFERRING,
            RequestStatus.DECODE_READY,
            RequestStatus.CANCELLED,
            RequestStatus.FAILED,
        }
    ),
    RequestStatus.TRANSFERRING: frozenset(
        {RequestStatus.DECODE_READY, RequestStatus.FAILED, RequestStatus.CANCELLED}
    ),
    RequestStatus.DECODE_READY: frozenset(
        {RequestStatus.DECODING, RequestStatus.CANCELLED, RequestStatus.FAILED}
    ),
    RequestStatus.DECODING: frozenset(
        {
            RequestStatus.DECODING,
            RequestStatus.FINISHED,
            RequestStatus.FAILED,
            RequestStatus.CANCELLED,
        }
    ),
    RequestStatus.FINISHED: frozenset(),
    RequestStatus.FAILED: frozenset(),
    RequestStatus.CANCELLED: frozenset(),
}

for _status, _targets in tuple(_ALLOWED_TRANSITIONS.items()):
    if _targets:
        _ALLOWED_TRANSITIONS[_status] = _targets | {RequestStatus.TIMED_OUT, RequestStatus.REJECTED}
_ALLOWED_TRANSITIONS[RequestStatus.TIMED_OUT] = frozenset()
_ALLOWED_TRANSITIONS[RequestStatus.REJECTED] = frozenset()


class Scheduler:
    """Own lifecycle state and delegate immutable plans to a CPU policy.

    Active work and bounded completed-result history are separate. The default
    FIFO policy can be replaced without changing the worker or model.
    """

    def __init__(
        self, *, max_completed_requests: int = 128, policy: SchedulingPolicy | None = None
    ) -> None:
        if max_completed_requests <= 0:
            raise ValueError("max_completed_requests must be positive")
        self.prefix_metrics: dict[str, int | float] = {
            "prefix_queries": 0,
            "prefix_query_tokens": 0,
            "prefix_hit_tokens": 0,
            "saved_prefill_tokens": 0,
            "prefix_hit_ratio": 0.0,
        }
        self.policy = policy if policy is not None else FIFOPolicy()
        self.max_completed_requests = max_completed_requests
        self._completed: OrderedDict[str, Request] = OrderedDict()
        self._requests: dict[str, Request] = {}
        self._waiting: deque[str] = deque()

    def schedule(self, snapshot: SchedulingSnapshot) -> SchedulePlan:
        """Generate a device-independent plan without changing request state."""
        return self.policy.schedule(snapshot)

    def record_prefix_metrics(self, metrics: dict[str, int | float]) -> None:
        """Observe actual executor admissions, never speculative cache lookups."""
        for name in self.prefix_metrics:
            self.prefix_metrics[name] = metrics.get(name, 0)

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
