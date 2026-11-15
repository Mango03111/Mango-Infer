"""Immutable request sampling policy shared by API, runtime and services."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Filter temperature -> top-k -> min-p -> top-p, then sample.

    Temperature zero is greedy and bypasses all probability filters. A seed
    owns a request-local device generator; other requests never consume it.
    """

    max_new_tokens: int = 16
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    ignore_eos: bool = False
    seed: int | None = None

    def __post_init__(self):
        for name in ("max_new_tokens", "top_k"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
        if self.max_new_tokens <= 0 or self.top_k < 0:
            raise ValueError("max_new_tokens must be positive; top_k must be non-negative")
        for name in ("temperature", "top_p", "min_p"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or not 0 <= self.min_p <= 1:
            raise ValueError("temperature >= 0, 0 < top_p <= 1 and 0 <= min_p <= 1 required")
        if type(self.ignore_eos) is not bool:
            raise TypeError("ignore_eos must be a boolean")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**63):
            raise ValueError("seed must be an integer in [0, 2**63)")


def resolve_sampling(
    sampling_params: SamplingParams | None = None,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    ignore_eos: bool | None = None,
) -> SamplingParams:
    """Resolve legacy keywords and reject contradictory duplicate arguments."""
    if sampling_params is not None and not isinstance(sampling_params, SamplingParams):
        raise TypeError("sampling_params must be SamplingParams")
    overrides = {
        k: v
        for k, v in {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "ignore_eos": ignore_eos,
        }.items()
        if v is not None
    }
    if sampling_params is None:
        return SamplingParams(**overrides)
    if any(getattr(sampling_params, k) != v for k, v in overrides.items()):
        raise ValueError("legacy sampling keywords conflict with sampling_params")
    return sampling_params
