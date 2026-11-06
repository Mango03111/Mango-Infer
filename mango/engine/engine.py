"""High-level engine facade for request submission."""

from __future__ import annotations

from itertools import count

from mango.control.request import Request
from mango.control.scheduler import Scheduler
from mango.engine.engine_args import EngineArgs


class Engine:
    """Owns request creation and delegates lifecycle control to a scheduler."""

    def __init__(self, args: EngineArgs, scheduler: Scheduler | None = None) -> None:
        self.args = args
        self.scheduler = scheduler or Scheduler()
        self._request_ids = count(1)

    def submit(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
    ) -> str:
        request_id = f"req-{next(self._request_ids)}"
        request = Request(
            request_id=request_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        self.scheduler.submit(request)
        return request_id

    def next_request(self) -> Request | None:
        return self.scheduler.pop_waiting()
