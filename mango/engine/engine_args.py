"""Configuration shared by engine entry points."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EngineArgs:
    model: str
    device: str = "cuda"
    dtype: str = "auto"
    max_batch_size: int = 1
    context_length: int = 2048
    block_size: int = 256
    num_blocks: int = 32
    token_budget: int = 512
    attention_backend: str = "sdpa"
    fast_ops: bool = False
    compile_prefill: bool = False
    cuda_graph: bool = False
    async_decode: bool = False
    max_completed_requests: int = 128
    prefix_backend: str = "none"

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        for name in ("context_length", "block_size", "num_blocks", "token_budget", "max_completed_requests"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.prefix_backend not in {"none", "hash", "radix"}:
            raise ValueError("prefix_backend must be none, hash or radix")
        if self.attention_backend not in {"sdpa", "flash"}:
            raise ValueError("attention_backend must be sdpa or flash")
