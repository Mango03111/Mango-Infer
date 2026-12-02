"""Configuration shared by engine entry points."""

from __future__ import annotations

from dataclasses import dataclass

from mango.kv.capacity import validate_capacity_options


@dataclass(frozen=True, slots=True)
class EngineArgs:
    model: str
    device: str = "cuda"
    dtype: str = "auto"
    quantization: str = "auto"
    max_batch_size: int = 1
    context_length: int = 2048
    block_size: int = 256
    num_blocks: int | None = 32
    token_budget: int = 512
    attention_backend: str = "sdpa"
    fast_ops: bool = False
    gpu_metadata: bool = True
    fused_norm_rope: bool = True
    fused_add_norm: bool = True
    compile_prefill: bool = False
    cuda_graph: bool = False
    async_decode: bool = False
    max_completed_requests: int = 128
    prefix_backend: str = "none"
    gpu_memory_utilization: float = 0.9
    memory_reserve_mb: float = 512
    kv_policy: str = "reserved"
    capacity_action: str = "preempt"
    max_wait_seconds: float | None = None
    request_timeout_seconds: float | None = None
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    distributed_backend: str = "auto"
    master_addr: str | None = None
    master_port: int | None = None
    moe_decode_backend: str = "auto"
    experimental_fp8: bool = False

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        for name in ("context_length", "block_size", "token_budget", "max_completed_requests"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.quantization not in {"auto", "none", "fp8", "nvfp4"}:
            raise ValueError("quantization must be auto, none, fp8, or nvfp4")
        for name in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.distributed_backend not in {"auto", "nccl", "gloo", "hccl"}:
            raise ValueError("distributed_backend must be auto, nccl, gloo or hccl")
        if self.master_port is not None and not 1 <= self.master_port <= 65535:
            raise ValueError("master_port must be between 1 and 65535")
        validate_capacity_options(
            self.num_blocks,
            self.gpu_memory_utilization,
            self.memory_reserve_mb,
            self.kv_policy,
            self.capacity_action,
            self.max_wait_seconds,
            self.request_timeout_seconds,
        )
        if self.prefix_backend not in {"none", "hash", "radix"}:
            raise ValueError("prefix_backend must be none, hash or radix")
        if self.attention_backend not in {"sdpa", "flash"}:
            raise ValueError("attention_backend must be sdpa or flash")
        if self.moe_decode_backend not in {"auto", "torch", "triton"}:
            raise ValueError("moe_decode_backend must be auto, torch or triton")
