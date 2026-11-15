"""Control-plane loop connecting scheduling to an executor."""

from __future__ import annotations

from collections.abc import Iterable

from mango.control.request import Request, RequestStatus, RequestValidationError
from mango.control.scheduler import Scheduler
from mango.engine.executor import Executor, WorkerResult
from mango.kv.capacity import KVCapacityError

_TERMINAL_METRICS = {
    RequestStatus.FINISHED: "completed_requests",
    RequestStatus.FAILED: "failed_requests",
    RequestStatus.CANCELLED: "cancelled_requests",
    RequestStatus.TIMED_OUT: "timed_out_requests",
    RequestStatus.REJECTED: "rejected_requests",
}


class EngineCore:
    """Dispatches queued requests and applies worker lifecycle events once."""

    def __init__(self, executor: Executor, scheduler: Scheduler | None = None) -> None:
        self.scheduler = scheduler if scheduler is not None else Scheduler()
        self.executor = executor
        self._closed = False
        self._metrics: dict[str, int | float] = {
            "submitted_requests": 0,
            "completed_requests": 0,
            "failed_requests": 0,
            "cancelled_requests": 0,
            "control_steps": 0,
            "timed_out_requests": 0,
            "rejected_requests": 0,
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
        try:
            self._dispatch_waiting()
            snapshot = self.executor.scheduling_snapshot()
            plan = self.scheduler.schedule(snapshot)
            results = self.executor.execute(plan)
            if plan.admissions:
                self.scheduler.record_prefix_metrics(self.executor.metrics)
            return self._apply_results(results)
        except Exception as exc:
            self._fail_inflight(exc)
            self.scheduler.record_prefix_metrics(self.executor.metrics)
            raise

    def run(self, *, max_steps: int | None = None) -> tuple[Request, ...]:
        """Run current work and return its objects independently of history eviction."""
        self._ensure_open()
        requests = tuple(self.scheduler.active_requests())
        steps = 0
        while self.has_unfinished:
            if max_steps is not None and steps >= max_steps:
                break
            self.step()
            steps += 1
        return requests

    def cancel(self, request_id: str) -> Request:
        self._ensure_open()
        request = self.scheduler.get(request_id)
        if request.is_finished:
            return request
        try:
            self.executor.cancel(request_id)
        except Exception as exc:
            self._fail_inflight(exc)
            raise
        self._finish(request, RequestStatus.CANCELLED)
        return request

    def get(self, request_id: str) -> Request:
        return self.scheduler.get(request_id)

    @property
    def has_unfinished(self) -> bool:
        return self.scheduler.active_count > 0

    @property
    def metrics(self) -> dict[str, int | float]:
        metrics = dict(self.executor.metrics)
        metrics.update(self._metrics)
        metrics["unfinished_requests"] = self.scheduler.active_count
        metrics["retained_results"] = self.scheduler.completed_count
        return metrics

    def clear_prefix_cache(self) -> None:
        self._ensure_open()
        self.executor.clear_prefix_cache()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.executor.close()
        finally:
            for request in tuple(self.scheduler.active_requests()):
                self._finish(request, RequestStatus.CANCELLED)
            self._closed = True

    def _dispatch_waiting(self) -> None:
        while (request := self.scheduler.pop_waiting()) is not None:
            self.scheduler.transition(request.request_id, RequestStatus.PREFILLING)
            try:
                self.executor.add_request(request)
            except (KVCapacityError, RequestValidationError) as exc:
                self._finish(request, RequestStatus.REJECTED, error=str(exc))

    def _apply_results(self, results: Iterable[WorkerResult]) -> tuple[WorkerResult, ...]:
        applied = []
        for result in results:
            request = self.scheduler.get_active(result.request_id)
            # Late terminal/token events, including results evicted from history,
            # must not mutate output, count twice or fail a new control step.
            if request is None:
                continue
            if (
                result.cached_tokens >= len(request.prompt_token_ids)
                and request.status == RequestStatus.PREFILLING
            ):
                self.scheduler.transition(request.request_id, RequestStatus.KV_READY)
                self.scheduler.transition(request.request_id, RequestStatus.DECODE_READY)
            request.generated_token_ids.extend(result.token_ids)
            if result.token_ids and request.status == RequestStatus.DECODE_READY:
                self.scheduler.transition(request.request_id, RequestStatus.DECODING)
            if result.finish_reason == "failed" or (
                result.error and result.finish_reason not in {"timeout", "rejected"}
            ):
                self.executor.cancel(request.request_id)
                self._finish(request, RequestStatus.FAILED, error=result.error)
            elif result.finished:
                request.finish_reason = result.finish_reason
                terminal = {
                    "cancelled": RequestStatus.CANCELLED,
                    "timeout": RequestStatus.TIMED_OUT,
                    "rejected": RequestStatus.REJECTED,
                }.get(result.finish_reason, RequestStatus.FINISHED)
                self._finish(request, terminal, error=result.error)
            applied.append(result)
        return tuple(applied)

    def _fail_inflight(self, error: Exception) -> None:
        message = str(error)
        cleanup_failed = False
        for request in tuple(self.scheduler.active_requests()):
            try:
                self.executor.cancel(request.request_id)
            except Exception:  # noqa: BLE001 - close the broken executor below
                cleanup_failed = True
            self._finish(request, RequestStatus.FAILED, error=message)
        if cleanup_failed:
            # Preserve the original execution error; an executor which cannot
            # cancel safely must be closed before any subsequent submission.
            try:
                self.executor.close()
            except Exception as cleanup_error:  # noqa: BLE001 - preserve the execution error
                error.add_note(f"executor close also failed: {cleanup_error}")
            finally:
                self._closed = True

    def _finish(self, request: Request, status: RequestStatus, *, error: str | None = None) -> None:
        if request.is_finished:
            return
        if error is not None:
            request.error = error
        if request.finish_reason is None:
            request.finish_reason = {
                RequestStatus.CANCELLED: "cancelled",
                RequestStatus.FAILED: "failed",
                RequestStatus.REJECTED: "rejected",
                RequestStatus.TIMED_OUT: "timeout",
            }.get(status, "length")
        self.scheduler.transition(request.request_id, status)
        self._metrics[_TERMINAL_METRICS[status]] += 1

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("engine core is closed")
