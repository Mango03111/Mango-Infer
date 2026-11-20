"""Tensor-parallel layers and mappings."""

from mango.distributed.tp.linear import ColumnParallelLinear, RowParallelLinear
from mango.distributed.tp.mappings import gather_tensor, reduce_tensor, split_tensor
from mango.distributed.tp.transform import apply_tensor_parallel

__all__ = [
    "ColumnParallelLinear",
    "RowParallelLinear",
    "apply_tensor_parallel",
    "gather_tensor",
    "reduce_tensor",
    "split_tensor",
]
