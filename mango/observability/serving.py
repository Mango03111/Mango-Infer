"""Request-triggered serving statistics and lifecycle logs."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from mango.observability.metrics import ServingMetrics
from mango.utils.logging import get_logger, log_fields


@dataclass(slots=True)
class _Request:
    request_id: str
    kind: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    started_at: float = 0.0
    first_token_at: float | None = None


class ServingStats:
    """One bounded statistics source for HTTP request logs and snapshots.

    The periodic task exists only while at least one valid generation request is
    active. Health checks and malformed requests never call ``begin``.
    """

    def __init__(self, engine, *, interval: float = 1.0, enabled: bool = True,
                 logger: logging.Logger | None = None, metrics: ServingMetrics | None = None):
        if interval <= 0:
            raise ValueError("online stats interval must be positive")
        self.engine = engine
        self.interval = float(interval)
        self.enabled = enabled
        self.logger = logger or get_logger("serving")
        self._metrics = metrics or ServingMetrics()
        self._active: dict[str, _Request] = {}
        self._task: asyncio.Task | None = None
        self._window_started: float | None = None
        self._window = self._new_window()
        self._total = self._new_window()

    @staticmethod
    def _new_window() -> dict[str, int | float]:
        return {"requests": 0, "prompt_tokens": 0, "generation_tokens": 0,
                "finished": 0, "failed": 0, "cancelled": 0, "timed_out": 0,
                "rejected": 0}

    @property
    def active_count(self) -> int:
        return len(self._active)

    async def begin(self, request_id: str, *, kind: str, prompt_tokens: int = 0) -> None:
        if request_id in self._active:
            return
        now = time.perf_counter()
        if not self._active:
            self._window_started = now
            self._window = self._new_window()
            if self.enabled and (self._task is None or self._task.done()):
                self._task = asyncio.create_task(self._run(), name="mango-online-stats")
        item = _Request(request_id, kind, max(0, int(prompt_tokens)), 0, now)
        self._active[request_id] = item
        self._metrics.begin_request()
        self._window["requests"] += 1
        self._total["requests"] += 1
        log_fields(self.logger, logging.INFO, "request started", request_id=request_id,
                   kind=kind, prompt_tokens=item.prompt_tokens)

    async def observe(self, request_id: str, *, token_count: int | None = None,
                      prompt_tokens: int | None = None) -> None:
        item = self._active.get(request_id)
        if item is None:
            return
        if prompt_tokens is not None:
            item.prompt_tokens = max(item.prompt_tokens, int(prompt_tokens))
        if token_count is not None:
            token_count = int(token_count)
            if token_count > 0 and item.first_token_at is None:
                item.first_token_at = time.perf_counter()
            item.output_tokens = max(item.output_tokens, token_count)

    async def finish(self, request_id: str, *, status: str, finish_reason: str | None = None,
                     error: str | None = None) -> None:
        item = self._active.pop(request_id, None)
        if item is None:
            return
        elapsed = max(time.perf_counter() - item.started_at, 1e-9)
        self._window["prompt_tokens"] += item.prompt_tokens
        self._window["generation_tokens"] += item.output_tokens
        self._total["prompt_tokens"] += item.prompt_tokens
        self._total["generation_tokens"] += item.output_tokens
        key = {"finished": "finished", "failed": "failed", "cancelled": "cancelled",
               "timed_out": "timed_out", "timeout": "timed_out", "rejected": "rejected"}.get(
                   status, "failed")
        self._window[key] += 1
        self._total[key] += 1
        ttft = None if item.first_token_at is None else max(item.first_token_at - item.started_at, 0.0)
        tpot = None
        if item.first_token_at is not None and item.output_tokens > 1:
            tpot = max(elapsed - (item.first_token_at - item.started_at), 0.0) / (item.output_tokens - 1)
        self._metrics.finish_request(
            kind=item.kind, status=status, prompt_tokens=item.prompt_tokens,
            generation_tokens=item.output_tokens, duration_seconds=elapsed,
            ttft_seconds=ttft, tpot_seconds=tpot,
        )
        log_fields(self.logger, logging.INFO, "request finished", request_id=request_id,
                   kind=item.kind, status=status, finish_reason=finish_reason,
                   prompt_tokens=item.prompt_tokens, generation_tokens=item.output_tokens,
                   duration_ms=round(elapsed * 1000, 3), error=error)
        if not self._active:
            await self._flush(final=True)
            self._window_started = None
            if self._task is not None and not self._task.done():
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
                self._task = None

    async def snapshot(self, *, final: bool = False) -> dict[str, Any]:
        engine_metrics = await self.engine.metrics()
        self._metrics.update_engine(engine_metrics)
        started = self._window_started or time.perf_counter()
        elapsed = max(time.perf_counter() - started, 1e-9)
        prompt = int(self._window["prompt_tokens"])
        generation = int(self._window["generation_tokens"])
        snapshot: dict[str, Any] = {
            "active_requests": len(self._active),
            "waiting_requests": int(engine_metrics.get("waiting_requests", 0)),
            "prompt_tokens": prompt,
            "generation_tokens": generation,
            "prompt_tps": round(prompt / elapsed, 3),
            "generation_tps": round(generation / elapsed, 3),
            "finished": int(self._window["finished"]),
            "failed": int(self._window["failed"]),
            "cancelled": int(self._window["cancelled"]),
            "timed_out": int(self._window["timed_out"]),
            "rejected": int(self._window["rejected"]),
            "window_seconds": round(elapsed, 3),
            "final": final,
        }
        for name in ("kv_usage_ratio", "kv_resident_usage_ratio", "prefix_hit_ratio",
                     "prefix_query_tokens", "prefix_hit_tokens", "preemptions",
                     "recomputed_tokens", "unfinished_requests", "queue_wait_seconds",
                     "max_queue_wait_seconds"):
            if name in engine_metrics:
                snapshot[name] = engine_metrics[name]
        snapshot.update(self._metrics.latency_summary())
        return snapshot

    async def metrics_snapshot(self) -> dict[str, object]:
        """Return runtime metrics plus bounded serving counters and histograms."""
        engine_metrics = await self.engine.metrics()
        self._metrics.update_engine(engine_metrics)
        return {**engine_metrics, "serving": self._metrics.snapshot()}

    async def prometheus(self) -> str:
        """Render metrics for Prometheus without starting the online log task."""
        engine_metrics = await self.engine.metrics()
        self._metrics.update_engine(engine_metrics)
        return self._metrics.prometheus()

    async def _flush(self, *, final: bool) -> None:
        if not self.enabled:
            return
        data = await self.snapshot(final=final)
        log_fields(self.logger, logging.INFO, "online stats", **data)

    async def _run(self) -> None:
        while self._active:
            await asyncio.sleep(self.interval)
            if self._active:
                await self._flush(final=False)
