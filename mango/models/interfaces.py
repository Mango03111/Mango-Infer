"""Contracts between native model families and the execution engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import torch
    from torch import nn

    from mango.compute.runtime import RuntimeConfig
    from mango.distributed.config import DistributedConfig
    from mango.distributed.pp import PipelineStage
    from mango.distributed.process_group import ParallelState
    from mango.kv import KVLayout, PagedKVCache
    from mango.kv.recurrent_state import RecurrentLayout, RecurrentStatePool
    from mango.models.config import ModelConfig


@dataclass(frozen=True, slots=True)
class ExecutionOptions:
    context_length: int
    attention_backend: str
    fast_ops: bool
    fused_norm_rope: bool
    fused_add_norm: bool
    moe_decode_backend: str
    experimental_fp8: bool = False


class NativeModel(Protocol):
    """A loaded model callable on already prepared device batches."""

    weight_dtype: torch.dtype
    weight_shard: ParallelState | None
    pipeline_stage: PipelineStage | None
    graph_batch_limit: int | None

    def __call__(
        self, ids: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor,
        tables: torch.Tensor, lengths: torch.Tensor, cu_query: torch.Tensor,
        prefill: bool, max_query: int, max_key: int,
    ) -> torch.Tensor: ...

    def logits(self, hidden: torch.Tensor) -> torch.Tensor | None: ...
    def parameters(self) -> Iterator[nn.Parameter]: ...
    def cache_layout(self, block_size: int) -> KVLayout: ...
    def bind_cache(self, pool: PagedKVCache) -> None: ...
    def compile_prefill(self) -> Callable[..., torch.Tensor]: ...


class RecurrentModel(NativeModel, Protocol):
    def recurrent_layout(self) -> RecurrentLayout: ...
    def bind_recurrent_state(self, pool: RecurrentStatePool) -> None: ...
    def forward_recurrent(
        self, ids: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor,
        tables: torch.Tensor, lengths: torch.Tensor, cu_query: torch.Tensor,
        prefill: bool, max_query: int, max_key: int, *, state_slots: tuple[int, ...],
        counts: tuple[int, ...],
    ) -> torch.Tensor: ...

    def forward_decode(
        self, ids: torch.Tensor, positions: torch.Tensor, slots: torch.Tensor,
        tables: torch.Tensor, lengths: torch.Tensor, cu_query: torch.Tensor,
        state_slots: torch.Tensor, max_key: int,
    ) -> torch.Tensor: ...


class ModelAdapter(Protocol):
    def validate_runtime(self, options: RuntimeConfig) -> None: ...
    def resolve_decode_backend(
        self, config: ModelConfig, device: torch.device, *, backend: str,
        cuda_graph: bool, distributed: bool,
    ) -> str: ...
    def validate_config(self, config: ModelConfig) -> None: ...
    def validate_parallel(self, config: ModelConfig, parallel: DistributedConfig) -> None: ...
    def load_local_weights(
        self, config: ModelConfig, state: ParallelState | None, device: torch.device, dtype: torch.dtype,
    ) -> nn.Module | None: ...
    def validate_checkpoint(self, config: ModelConfig) -> None: ...
    def apply_tensor_parallel(self, model: nn.Module, state: ParallelState) -> None: ...
    def build_execution(
        self, model: nn.Module, config: ModelConfig, state: ParallelState | None,
        options: ExecutionOptions,
    ) -> NativeModel: ...
