"""Bounded serving metrics and Prometheus exposition without external dependencies."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

DEFAULT_LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
                           1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


def _label_key(labels: dict[str, str] | None) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


@dataclass(slots=True)
class Histogram:
    buckets: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS
    count: int = 0
    total: float = 0.0
    _counts: list[int] = field(init=False, repr=False)

    def __post_init__(self):
        if not self.buckets or any(not math.isfinite(x) or x <= 0 for x in self.buckets):
            raise ValueError("histogram buckets must be finite and positive")
        if tuple(sorted(self.buckets)) != self.buckets:
            raise ValueError("histogram buckets must be sorted")
        self._counts = [0] * len(self.buckets)

    def observe(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value) or value < 0:
            return
        self.count += 1
        self.total += value
        for index, bound in enumerate(self.buckets):
            if value <= bound:
                self._counts[index] += 1

    def snapshot(self) -> dict[str, object]:
        cumulative = list(self._counts)
        quantiles = {
            "p50": self.quantile(0.50),
            "p90": self.quantile(0.90),
            "p99": self.quantile(0.99),
        }
        return {
            "count": self.count,
            "sum": round(self.total, 9),
            "buckets": {str(bound): count for bound, count in zip(self.buckets, cumulative)},
            "quantiles": quantiles,
        }

    def quantile(self, quantile: float) -> float | None:
        if not self.count:
            return None
        rank = max(1, math.ceil(self.count * quantile))
        for bound, count in zip(self.buckets, self._counts):
            if count >= rank:
                return bound
        return float("inf")

    def prometheus(self, name: str, labels: tuple[tuple[str, str], ...] = ()) -> list[str]:
        lines = []
        cumulative = 0
        for bound, count in zip(self.buckets, self._counts):
            cumulative = count
            values = labels + (("le", str(bound)),)
            lines.append(f"{name}_bucket{_format_labels(values)} {cumulative}")
        inf_labels = labels + (("le", "+Inf"),)
        lines.append(f"{name}_bucket{_format_labels(inf_labels)} {self.count}")
        lines.append(f"{name}_sum{_format_labels(labels)} {self.total:.9g}")
        lines.append(f"{name}_count{_format_labels(labels)} {self.count}")
        return lines


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    return "{" + ",".join(f'{key}="{_escape(value)}"' for key, value in labels) + "}"


class ServingMetrics:
    """A bounded metric registry shared by logs, JSON snapshots and Prometheus."""

    def __init__(self) -> None:
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], Histogram] = {}

    def inc(self, name: str, value: float = 1.0, *, labels: dict[str, str] | None = None) -> None:
        if not math.isfinite(float(value)):
            return
        self._counters[(name, _label_key(labels))] += float(value)

    def set_gauge(self, name: str, value: float, *, labels: dict[str, str] | None = None) -> None:
        # Serving gauges currently have no labels; reject them explicitly to keep
        # cardinality bounded and the JSON shape stable.
        if labels:
            raise ValueError("serving gauges do not support labels")
        if math.isfinite(float(value)):
            self._gauges[name] = float(value)

    def observe(self, name: str, value: float, *, labels: dict[str, str] | None = None) -> None:
        key = (name, _label_key(labels))
        histogram = self._histograms.setdefault(key, Histogram())
        histogram.observe(value)

    def begin_request(self) -> None:
        self._gauges["active_requests"] = self._gauges.get("active_requests", 0.0) + 1

    def finish_request(self, *, kind: str, status: str, prompt_tokens: int,
                       generation_tokens: int, duration_seconds: float,
                       ttft_seconds: float | None, tpot_seconds: float | None) -> None:
        self._gauges["active_requests"] = max(0.0, self._gauges.get("active_requests", 0.0) - 1)
        labels = {"kind": kind, "status": status}
        self.inc("requests_total", labels=labels)
        self.inc("prompt_tokens_total", prompt_tokens)
        self.inc("generation_tokens_total", generation_tokens)
        self.observe("request_duration_seconds", duration_seconds)
        if ttft_seconds is not None:
            self.observe("time_to_first_token_seconds", ttft_seconds, labels={"kind": kind})
        if tpot_seconds is not None:
            self.observe("time_per_output_token_seconds", tpot_seconds, labels={"kind": kind})

    def update_engine(self, engine_metrics: dict[str, int | float]) -> None:
        for name in ("waiting_requests", "kv_usage_ratio", "kv_resident_usage_ratio",
                     "prefix_hit_ratio", "preemptions", "recomputed_tokens",
                     "queue_wait_seconds", "max_queue_wait_seconds", "dp_ready_replicas",
                     "dp_inflight_requests", "dp_failed_requests"):
            if name in engine_metrics:
                self._gauges[name] = float(engine_metrics[name])

    def latency_summary(self) -> dict[str, float | int | None]:
        result: dict[str, float | int | None] = {}
        names = {
            "request_duration_seconds": "request_latency",
            "time_to_first_token_seconds": "ttft",
            "time_per_output_token_seconds": "tpot",
        }
        for (name, labels), histogram in self._histograms.items():
            if labels:
                continue
            prefix = names.get(name)
            if prefix is None:
                continue
            summary = histogram.snapshot()
            result[f"{prefix}_count"] = summary["count"]
            for quantile in ("p50", "p90", "p99"):
                value = summary["quantiles"][quantile]
                result[f"{prefix}_{quantile}_ms"] = None if value is None else round(value * 1000, 3)
        return result

    def snapshot(self) -> dict[str, object]:
        counters: dict[str, float | int] = {}
        for (name, labels), value in sorted(self._counters.items()):
            key = name if not labels else name + _format_labels(labels)
            counters[key] = int(value) if value.is_integer() else value
        histograms: dict[str, object] = {}
        for (name, labels), histogram in sorted(self._histograms.items()):
            key = name if not labels else name + _format_labels(labels)
            histograms[key] = histogram.snapshot()
        return {
            "counters": counters,
            "gauges": {name: int(value) if value.is_integer() else value
                        for name, value in sorted(self._gauges.items())},
            "histograms": histograms,
        }

    def prometheus(self) -> str:
        lines = [
            "# HELP mango_active_requests Current active generation requests.",
            "# TYPE mango_active_requests gauge",
            f"mango_active_requests {self._gauges.get('active_requests', 0):.9g}",
        ]
        for name, value in sorted(self._gauges.items()):
            if name == "active_requests":
                continue
            lines.extend((f"# TYPE mango_{name} gauge", f"mango_{name} {value:.9g}"))
        counter_names = sorted({name for name, _ in self._counters})
        for name in counter_names:
            lines.extend((f"# TYPE mango_{name} counter",))
            for (metric, labels), value in sorted(self._counters.items()):
                if metric == name:
                    lines.append(f"mango_{name}{_format_labels(labels)} {value:.9g}")
        histogram_names = sorted({name for name, _ in self._histograms})
        for name in histogram_names:
            lines.extend((f"# TYPE mango_{name} histogram",))
            for (metric, labels), histogram in sorted(self._histograms.items()):
                if metric == name:
                    lines.extend(histogram.prometheus(f"mango_{name}", labels))
        return "\n".join(lines) + "\n"
