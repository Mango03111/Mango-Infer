"""High-level engine facade for request submission."""

from __future__ import annotations

from itertools import count

from mango.control.request import Request, RequestStatus
from mango.control.scheduler import Scheduler
from mango.engine.engine_args import EngineArgs
from mango.engine.engine_core import EngineCore
from mango.engine.executor import WorkerResult


class Engine:
    """Owns request creation and optionally drives a device executor."""

    def __init__(
        self,
        args: EngineArgs,
        scheduler: Scheduler | None = None,
        core: EngineCore | None = None,
    ) -> None:
        self.args = args
        self.core = core
        self.scheduler = core.scheduler if core is not None else scheduler or Scheduler()
        self._request_ids = count(1)

    @classmethod
    def from_pretrained(cls, args: EngineArgs) -> Engine:
        from mango.engine.worker import SingleGPUWorker

        worker = SingleGPUWorker.from_engine_args(args)
        return cls(args, core=EngineCore(worker))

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
        if self.core is not None:
            self.core.submit(request)
        else:
            self.scheduler.submit(request)
        return request_id

    def next_request(self) -> Request | None:
        return self.scheduler.pop_waiting()

    def step(self) -> tuple[WorkerResult, ...]:
        if self.core is None:
            raise RuntimeError("engine has no executor; use Engine.from_pretrained()")
        return self.core.step()

    def run(self, *, max_steps: int | None = None) -> tuple[Request, ...]:
        if self.core is None:
            raise RuntimeError("engine has no executor; use Engine.from_pretrained()")
        return self.core.run(max_steps=max_steps)

    def cancel(self, request_id: str) -> Request:
        if self.core is None:
            request = self.scheduler.get(request_id)
            if request.is_finished:
                return request
            self.scheduler.transition(request_id, RequestStatus.CANCELLED)
            return request
        return self.core.cancel(request_id)

    def close(self) -> None:
        if self.core is not None:
            self.core.close()

    @property
    def metrics(self) -> dict[str, int | float]:
        if self.core is None:
            return {}
        return self.core.metrics
