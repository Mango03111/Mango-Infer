"""High-level engine facade for request submission and generation."""

from __future__ import annotations

from itertools import count

from mango.control.request import Request, RequestStatus
from mango.control.scheduler import Scheduler
from mango.engine.engine_args import EngineArgs
from mango.engine.engine_core import EngineCore
from mango.engine.executor import WorkerResult
from mango.engine.output import GenerationOutput
from mango.sampling import SamplingParams


class Engine:
    """Public request API backed by the EngineCore control loop."""

    def __init__(
        self,
        args: EngineArgs,
        scheduler: Scheduler | None = None,
        core: EngineCore | None = None,
    ) -> None:
        self.args = args
        self.core = core
        if core is not None:
            self.scheduler = core.scheduler
        elif scheduler is not None:
            self.scheduler = scheduler
        else:
            self.scheduler = Scheduler(max_completed_requests=args.max_completed_requests)
        self._request_ids = count(1)

    @classmethod
    def from_pretrained(cls, args: EngineArgs, *, scheduler: Scheduler | None = None) -> Engine:
        from mango.engine.worker import SingleGPUWorker

        worker = SingleGPUWorker.from_engine_args(args)
        if scheduler is None:
            scheduler = Scheduler(max_completed_requests=args.max_completed_requests)
        return cls(args, core=EngineCore(worker, scheduler))

    def decode_tokens(self, token_ids) -> str:
        if self.core is None or not hasattr(self.core.executor, "decode"):
            raise RuntimeError("engine tokenizer is unavailable")
        return self.core.executor.decode(token_ids)

    def encode_text(self, prompt: str) -> tuple[int, ...]:
        if self.core is None or not hasattr(self.core.executor, "encode_text"):
            raise RuntimeError("engine tokenizer is unavailable")
        return self.core.executor.encode_text(prompt)

    def encode_chat(self, messages, **template_kwargs) -> tuple[int, ...]:
        if self.core is None or not hasattr(self.core.executor, "encode_chat"):
            raise RuntimeError("engine tokenizer is unavailable")
        return self.core.executor.encode_chat(messages, **template_kwargs)

    def submit(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        sampling_params: SamplingParams | None = None,
        priority: int = 0,
        deadline: float | None = None,
        max_wait_seconds: float | None = None,
    ) -> str:
        request_id = f"req-{next(self._request_ids)}"
        request = Request(
            request_id=request_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            sampling_params=sampling_params,
            priority=priority,
            deadline=deadline,
            max_wait_seconds=max_wait_seconds,
        )
        self._submit_request(request)
        return request_id

    def submit_tokens(
        self,
        token_ids: tuple[int, ...] | list[int],
        *,
        prompt: str = "<tokenized prompt>",
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        sampling_params: SamplingParams | None = None,
        priority: int = 0,
        deadline: float | None = None,
        max_wait_seconds: float | None = None,
    ) -> str:
        """Submit pre-tokenized input for benchmark and embedding callers."""
        request_id = f"req-{next(self._request_ids)}"
        request = Request(
            request_id=request_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            sampling_params=sampling_params,
            prompt_token_ids=tuple(token_ids),
            priority=priority,
            deadline=deadline,
            max_wait_seconds=max_wait_seconds,
        )
        self._submit_request(request)
        return request_id

    def _submit_request(self, request: Request) -> None:
        if self.core is not None:
            self.core.submit(request)
        else:
            self.scheduler.submit(request)

    def next_request(self) -> Request | None:
        return self.scheduler.pop_waiting()

    def get_request(self, request_id: str) -> Request:
        if self.core is not None:
            return self.core.get(request_id)
        return self.scheduler.get(request_id)

    def step(self) -> tuple[WorkerResult, ...]:
        if self.core is None:
            raise RuntimeError("engine has no executor; use Engine.from_pretrained()")
        return self.core.step()

    def run(self, *, max_steps: int | None = None) -> tuple[Request, ...]:
        if self.core is None:
            raise RuntimeError("engine has no executor; use Engine.from_pretrained()")
        return self.core.run(max_steps=max_steps)

    def wait(self, request_id: str, *, max_steps: int | None = None) -> Request:
        """Run until one request is complete, then return its control object."""
        request = self.get_request(request_id)
        steps = 0
        while not request.is_finished:
            if max_steps is not None and steps >= max_steps:
                break
            self.step()
            steps += 1
        return request

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        sampling_params: SamplingParams | None = None,
    ) -> GenerationOutput:
        """Submit one prompt, execute it, and return decoded output."""
        request_id = self.submit(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            sampling_params=sampling_params,
        )
        request = self.wait(request_id)
        return self.output(request.request_id)

    def generate_stream(
        self,
        prompt: str,
        *,
        sampling_params: SamplingParams | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ):
        """Drive one request and yield deltas; close the iterator to cancel early.

        Other submitted requests continue to advance, but callers should use
        AsyncEngine to consume multiple independent streams concurrently.
        """
        from mango.engine.stream import StreamState

        rid = self.submit(
            prompt,
            sampling_params=sampling_params,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        request = self.get_request(rid)
        state = StreamState(request)
        try:
            while not state.finished:
                if not request.is_finished:
                    try:
                        self.step()
                    except Exception:
                        # EngineCore records failures before raising. Deliver
                        # that terminal notification through the stream.
                        if not request.is_finished:
                            raise
                chunk = state.update(self)
                if chunk is not None:
                    yield chunk
        finally:
            if not request.is_finished:
                self.cancel(rid)

    def output(self, request_id: str) -> GenerationOutput:
        request = self.get_request(request_id)
        text = self._decode(request.generated_token_ids)
        return GenerationOutput(
            request_id=request.request_id,
            text=text,
            token_ids=tuple(request.generated_token_ids),
            prompt_token_count=len(request.prompt_token_ids),
            status=request.status,
            finish_reason=request.finish_reason,
            error=request.error,
        )

    def cancel(self, request_id: str) -> Request:
        if self.core is None:
            request = self.scheduler.get(request_id)
            if request.is_finished:
                return request
            self.scheduler.transition(request_id, RequestStatus.CANCELLED)
            return request
        return self.core.cancel(request_id)

    def release(self, request_id: str) -> None:
        """Discard a terminal result; active requests must be cancelled first.

        Otherwise the newest ``max_completed_requests`` results remain queryable.
        """
        self.scheduler.release(request_id)

    def clear_prefix_cache(self) -> None:
        """Drop reusable prefixes while preserving KV referenced by live work."""
        if self.core is None:
            raise RuntimeError("engine has no executor; use Engine.from_pretrained()")
        self.core.clear_prefix_cache()

    def close(self) -> None:
        if self.core is not None:
            self.core.close()

    @property
    def metrics(self) -> dict[str, int | float]:
        if self.core is None:
            return {}
        return self.core.metrics

    def _decode(self, token_ids: list[int]) -> str:
        if self.core is None:
            return ""
        decoder = getattr(self.core.executor, "decode", None)
        if decoder is None:
            return ""
        return str(decoder(token_ids))
