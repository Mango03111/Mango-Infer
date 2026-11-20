"""Model-specific execution adapters."""

from mango.compute.models.qwen3_moe import Qwen3MoeSpec, is_sparse_layer

__all__ = ["Qwen3MoeSpec", "is_sparse_layer"]
