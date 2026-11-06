"""KV-cache layout description independent of a specific kernel backend."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class KVLayout:
    num_layers: int
    num_kv_heads: int
    head_size: int
    block_size: int = 16
    dtype: str = "float16"

    def __post_init__(self) -> None:
        for name in ("num_layers", "num_kv_heads", "head_size", "block_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def bytes_per_token(self) -> int:
        dtype_bytes = {"float16": 2, "bfloat16": 2, "float32": 4, "float8": 1}.get(self.dtype)
        if dtype_bytes is None:
            raise ValueError(f"unsupported dtype: {self.dtype}")
        # K and V each contain one value per layer/head/element.
        return 2 * self.num_layers * self.num_kv_heads * self.head_size * dtype_bytes

    @property
    def bytes_per_block(self) -> int:
        return self.block_size * self.bytes_per_token
