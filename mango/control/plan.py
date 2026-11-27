"""Immutable, tensor-free contracts for scheduling and device execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class SchedulingLimits:
    context_length: int
    block_size: int
    num_blocks: int
    max_batch_size: int
    token_budget: int
    kv_policy: str = "reserved"
    capacity_action: str = "preempt"

    def __post_init__(self) -> None:
        if (
            min(
                self.context_length,
                self.block_size,
                self.num_blocks,
                self.max_batch_size,
                self.token_budget,
            )
            <= 0
        ):
            raise ValueError("scheduling limits must be positive")
        if self.kv_policy not in {"reserved", "dynamic"}:
            raise ValueError("invalid KV policy")
        if self.capacity_action not in {"queue", "reject", "preempt"}:
            raise ValueError("invalid capacity action")


@dataclass(frozen=True, slots=True)
class RequestState:
    request_id: str
    prompt_tokens: int
    max_new_tokens: int
    cached_tokens: int = 0
    generated_tokens: int = 0
    allocated_blocks: int = 0
    priority: int = 0
    temperature: float = 0.0
    prefix_blocks: tuple[tuple[int, int], ...] = ()
    block_ids: tuple[int, ...] = ()
    original_prompt_tokens: int = 0
    expired_reason: str | None = None
    prefill_checkpoint: int = 0

    def prefill_count(self, count: int) -> int:
        """Do not cross the requested checkpoint before it can be materialized."""
        remaining = self.prefill_checkpoint - self.cached_tokens
        return min(count, remaining) if remaining > 0 else count

    def reservation(self, block_size: int) -> int:
        return (
            (self.original_prompt_tokens or self.prompt_tokens)
            + self.max_new_tokens
            + block_size
            - 1
        ) // block_size


@dataclass(frozen=True, slots=True)
class SchedulingSnapshot:
    runtime_id: str
    version: int
    limits: SchedulingLimits
    active: tuple[RequestState, ...] = ()
    waiting: tuple[RequestState, ...] = ()
    reserved_blocks: int = 0
    free_blocks: int = 0
    pending_ids: tuple[str, ...] = ()
    async_decode: bool = False
    evictable_blocks: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Admission:
    request_id: str
    reserved_blocks: int
    cached_tokens: int = 0
    prefix_blocks: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class RequestStep:
    request_id: str
    cached_tokens: int
    num_tokens: int
    new_blocks: int
    priority: int = 0


@dataclass(frozen=True, slots=True)
class ExecutionBatch:
    phase: Literal["prefill", "decode"]
    requests: tuple[RequestStep, ...]


@dataclass(frozen=True, slots=True)
class BlockedRequest:
    request_id: str
    reason: Literal["kv_capacity", "batch_capacity", "token_budget"]


@dataclass(frozen=True, slots=True)
class Termination:
    request_id: str
    reason: Literal["timeout", "rejected"]


@dataclass(frozen=True, slots=True)
class SchedulePlan:
    runtime_id: str
    version: int
    token_budget: int
    admissions: tuple[Admission, ...] = ()
    batches: tuple[ExecutionBatch, ...] = ()
    blocked: tuple[BlockedRequest, ...] = ()
    resolve_pending: bool = False
    async_decode: bool = False
    preemptions: tuple[str, ...] = ()
    terminations: tuple[Termination, ...] = ()

    @property
    def num_scheduled_tokens(self) -> int:
        return sum(item.num_tokens for batch in self.batches for item in batch.requests)

    @property
    def has_work(self) -> bool:
        return bool(self.batches or self.resolve_pending or self.preemptions or self.terminations)
