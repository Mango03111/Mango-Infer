"""Tensor-parallel layers and mappings."""

from mango.distributed.tp.linear import ColumnParallelLinear, RowParallelLinear
from mango.distributed.tp.mappings import gather_tensor, reduce_tensor, split_tensor

__all__ = [
    "ColumnParallelLinear",
    "RowParallelLinear",
    "gather_tensor",
    "reduce_tensor",
    "split_tensor",
]
