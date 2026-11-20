"""Apply tensor parallel wrappers to supported decoder layers."""

from __future__ import annotations

from torch import nn

from mango.distributed.process_group import ParallelState
from mango.distributed.tp.linear import ColumnParallelLinear, RowParallelLinear


def _replace(parent: nn.Module, name: str, replacement: nn.Module) -> None:
    setattr(parent, name, replacement)


def apply_tensor_parallel(model: nn.Module, state: ParallelState) -> nn.Module:
    """Shard Qwen-style attention and MLP projections in-place.

    Embeddings and the final vocabulary projection remain replicated so the
    Hugging Face generation API can continue to produce full logits on every
    rank. Projection weights are sharded and their collective boundaries are
    explicit, which keeps the implementation reusable for later native layers.
    """
    if state.tp_size == 1:
        return model
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise ValueError("tensor parallelism currently requires a decoder model with model.layers")
    for layer in layers:
        attention = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj"):
            _replace(attention, name, ColumnParallelLinear(getattr(attention, name), state))
        _replace(attention, "o_proj", RowParallelLinear(attention.o_proj, state))
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj"):
            if hasattr(mlp, name):
                _replace(mlp, name, ColumnParallelLinear(getattr(mlp, name), state))
        if hasattr(mlp, "down_proj"):
            _replace(mlp, "down_proj", RowParallelLinear(mlp.down_proj, state))
    return model
