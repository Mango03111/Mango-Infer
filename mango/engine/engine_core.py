"""Control-plane loop connecting scheduling to an executor."""

from __future__ import annotations

from collections.abc import Iterable

from mango.control.request import Request, RequestStatus
from mango.control.scheduler import Scheduler
from mango.engine.executor import Executor, WorkerResult


class EngineCore:
    """Dispatches queued requests and applies worker lifecycle events."""

    def __init__(self, executor: Executor, scheduler: Scheduler | None = None) -> None:
        self.scheduler = scheduler or Scheduler()
        self.executor = executor
        self._closed = False
        self._metrics: dict[str, int | float] = {
            "submitted_requests": 0,
            "completed_requests": 0,
            "failed_requests": 0,
            "cancelled_requests": 0,
            "control_steps": 0,
        }

    def submit(self, request: Request) -> None:
        self._ensure_open()
        self.scheduler.submit(request)
        self._metrics["submitted_requests"] += 1

    def step(self) -> tuple[WorkerResult, ...]:
        self._ensure_open()
        if not self.has_unfinished:
            return ()
        self._metrics["control_steps"] += 1
        self._dispatch_waiting()
        try:
            results = self.executor.step()
        except Exception as exc:
            self._fail_inflight(str(exc))
            raise
        self._apply_results(results)
        return results

    def run(self, *, max_steps: int | None = None) -> tuple[Request, ...]:
        self._ensure_open()
        steps = 0
        while self.has_unfinished:
            if max_steps is not None and steps >= max_steps:
                break
            self.step()
            steps += 1
        return tuple(self.scheduler.all_requests())

    def cancel(self, request_id: str) -> Request:
        self._ensure_open()
        request = self.scheduler.get(request_id)
        if request.is_finished:
            return request
        self.executor.cancel(request_id)
        self._transition_to(request, RequestStatus.CANCELLED)
        self._metrics["cancelled_requests"] += 1
        return request

    def get(self, request_id: str) -> Request:
        return self.scheduler.get(request_id)

    @property
    def has_unfinished(self) -> bool:
        return any(not request.is_finished for request in self.scheduler.all_requests())

    @property
    def metrics(self) -> dict[str, int | float]:
        metrics = dict(self.executor.metrics)
        metrics.update(self._metrics)
        metrics["unfinished_requests"] = sum(
            not request.is_finished for request in self.scheduler.all_requests()
        )
        return metrics

    def close(self) -> None:
        if self._closed:
            return
        self.executor.close()
        for request in self.scheduler.all_requests():
            if not request.is_finished:
                self._transition_to(request, RequestStatus.CANCELLED)
                self._metrics["cancelled_requests"] += 1
        self._closed = True

    def _dispatch_waiting(self) -> None:
        while (request := self.scheduler.pop_waiting()) is not None:
            try:
                self.scheduler.transition(request.request_id, RequestStatus.PREFILLING)
                self.executor.add_request(request)
            except Exception as exc:
                request.error = str(exc) if hasattr(request, "error") else None
                self._transition_to(request, RequestStatus.FAILED)
                raise

    def _apply_results(self, results: Iterable[WorkerResult]) -> None:
        for result in results:
            request = self.scheduler.get(result.request_id)
            if (
                result.cached_tokens >= len(request.prompt_token_ids)
                and request.status == RequestStatus.PREFILLING
            ):
                    self.scheduler.transition(request.request_id, RequestStatus.KV_READY)
                    self.scheduler.transition(request.request_id, RequestStatus.DECODE_READY)
            request.generated_token_ids.extend(result.token_ids)
            if result.token_ids and request.status == RequestStatus.DECODE_READY:
                self.scheduler.transition(request.request_id, RequestStatus.DECODING)
            if result.error:
                request.error = result.error
                self._transition_to(request, RequestStatus.FAILED)
                self._metrics["failed_requests"] += 1
            elif result.finished:
                terminal = (
                    RequestStatus.CANCELLED
                    if result.finish_reason == "cancelled"
                    else RequestStatus.FAILED
                    if result.finish_reason == "failed"
                    else RequestStatus.FINISHED
                )
                self._transition_to(request, terminal)
                self._metrics[
                    "cancelled_requests" if terminal == RequestStatus.CANCELLED else "completed_requests"
                ] += 1

    def _fail_inflight(self, message: str) -> None:
        for request in self.scheduler.all_requests():
            if not request.is_finished:
                request.error = message
                self._transition_to(request, RequestStatus.FAILED)
                self._metrics["failed_requests"] += 1

    def _transition_to(self, request: Request, status: RequestStatus) -> None:
        if request.status == status or request.is_finished:
            return
        self.scheduler.transition(request.request_id, status)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("engine core is closed")
