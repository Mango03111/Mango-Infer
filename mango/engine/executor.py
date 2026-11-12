"""Execution contracts between the control plane and device workers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from mango.control.plan import SchedulePlan, SchedulingSnapshot
from mango.control.request import Request


@dataclass(frozen=True, slots=True)
class WorkerResult:
    """Observable changes produced by one executor step."""

    request_id: str
    token_ids: tuple[int, ...] = ()
    cached_tokens: int = 0
    finished: bool = False
    finish_reason: str | None = None
    error: str | None = None


class Executor(Protocol):
    """Minimal executor contract consumed by :class:`EngineCore`."""

    def add_request(self, request: Request) -> None: ...

    def scheduling_snapshot(self) -> SchedulingSnapshot: ...

    def execute(self, plan: SchedulePlan) -> tuple[WorkerResult, ...]: ...

    def cancel(self, request_id: str) -> None: ...

    def clear_prefix_cache(self) -> None: ...

    def close(self) -> None: ...

    @property
    def metrics(self) -> dict[str, int | float]: ...
