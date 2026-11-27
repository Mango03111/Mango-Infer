"""Tensor-backed paged KV cache."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mango.kv.cache_manager import KVManager
from mango.kv.hybrid_prefix import HybridPrefixCache
from mango.kv.kv_layout import KVLayout
from mango.kv.prefix import PrefixCache
from mango.kv.recurrent_state import RecurrentStatePool


class PagedKVCache:
    """Stores key/value tensors in fixed-size logical blocks."""

    def __init__(
        self,
        layout: KVLayout,
        num_blocks: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float16,
        prefix_backend: str = "none",
        scratch_blocks: int = 0,
        recurrent: RecurrentStatePool | None = None,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.layout = layout
        self.device = torch.device(device)
        self.dtype = dtype
        self.manager = KVManager(num_blocks=num_blocks, block_size=layout.block_size)
        self.prefix = (
            HybridPrefixCache(self.manager, recurrent)
            if recurrent is not None and prefix_backend in {"hash", "radix"}
            else PrefixCache(self.manager, prefix_backend)
        )
        self._tables: dict[str, list[int]] = {}
        # Scratch blocks are addressable by graph capture only, outside KVManager.
        shape = (
            layout.num_layers,
            num_blocks + scratch_blocks,
            layout.block_size,
            layout.num_kv_heads,
            layout.head_size,
        )
        self.key_cache = torch.empty(shape, device=self.device, dtype=dtype)
        self.value_cache = torch.empty_like(self.key_cache)

    def allocate(self, request_id: str, num_tokens: int) -> tuple[int, ...]:
        if request_id in self._tables:
            raise ValueError("request already has a block table; use reserve")
        return self.reserve(request_id, num_tokens)

    def reserve(self, request_id: str, num_tokens: int) -> tuple[int, ...]:
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")
        table = self._tables.get(request_id, [])
        count = (num_tokens + self.layout.block_size - 1) // self.layout.block_size
        if count > len(table):
            self.prefix.reclaim(count - len(table))
            new_blocks = self.manager.allocate(request_id, count - len(table))
            table = table + [block.block_id for block in new_blocks]
            self._tables[request_id] = table
        return tuple(table)

    def allocated_blocks(self, request_id: str) -> int:
        """CPU page count for scheduling; zero before a request gets a table."""
        return len(self._tables.get(request_id, ()))

    def table(self, request_id: str) -> tuple[int, ...]:
        return tuple(self._tables[request_id])

    def _validate_blocks(self, block_ids):
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("duplicate physical blocks")
        for block_id in block_ids:
            block = self.manager.get(block_id)
            if block.ref_count <= 0:
                raise ValueError("block is not allocated")
        if block_ids and not self.manager.shared_holders(block_ids):
            raise ValueError("blocks belong to different requests")

    def attach_prefix(self, request_id: str, refs: tuple[tuple[int, int], ...]):
        if request_id in self._tables:
            raise ValueError("request already has a block table")
        self.manager.acquire(request_id, refs)
        if refs:
            self._tables[request_id] = [bid for bid, _ in refs]
            self.prefix.touch(refs)

    @property
    def available_blocks(self) -> int:
        return self.manager.free_blocks + len(self.manager.evictable_blocks)

    def write(
        self,
        layer: int,
        block_ids: Sequence[int],
        keys: torch.Tensor,
        values: torch.Tensor,
        *,
        token_offset: int = 0,
    ) -> None:
        self._validate_layer(layer)
        self._validate_blocks(block_ids)
        if keys.shape != values.shape:
            raise ValueError("keys and values must have the same shape")
        expected = (keys.shape[0], self.layout.num_kv_heads, self.layout.head_size)
        if tuple(keys.shape) != expected:
            raise ValueError(
                f"expected KV shape [tokens, kv_heads, head_size], got {tuple(keys.shape)}"
            )
        if token_offset < 0:
            raise ValueError("token_offset must be non-negative")
        capacity = len(block_ids) * self.layout.block_size
        if token_offset + keys.shape[0] > capacity:
            raise ValueError("KV write exceeds supplied block capacity")
        touched = {block_ids[p // self.layout.block_size]
                   for p in range(token_offset, token_offset + keys.shape[0])}
        if any(self.manager.is_cached(bid) for bid in touched):
            raise ValueError("cannot overwrite an immutable prefix page")
        for index in range(keys.shape[0]):
            logical = token_offset + index
            block_index, offset = divmod(logical, self.layout.block_size)
            block_id = block_ids[block_index]
            self.key_cache[layer, block_id, offset].copy_(keys[index].to(self.device, self.dtype))
            self.value_cache[layer, block_id, offset].copy_(
                values[index].to(self.device, self.dtype)
            )

    def read(
        self,
        layer: int,
        block_ids: Sequence[int],
        num_tokens: int,
        *,
        token_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_layer(layer)
        self._validate_blocks(block_ids)
        if num_tokens < 0 or token_offset < 0:
            raise ValueError("num_tokens and token_offset must be non-negative")
        capacity = len(block_ids) * self.layout.block_size
        if token_offset + num_tokens > capacity:
            raise ValueError("KV read exceeds supplied block capacity")
        keys = torch.empty(
            (num_tokens, self.layout.num_kv_heads, self.layout.head_size),
            device=self.device,
            dtype=self.dtype,
        )
        values = torch.empty_like(keys)
        for index in range(num_tokens):
            logical = token_offset + index
            block_index, offset = divmod(logical, self.layout.block_size)
            block_id = block_ids[block_index]
            keys[index].copy_(self.key_cache[layer, block_id, offset])
            values[index].copy_(self.value_cache[layer, block_id, offset])
        return keys, values

    def release(self, request_id: str) -> None:
        self.manager.release(request_id)
        self._tables.pop(request_id, None)

    def _validate_layer(self, layer: int) -> None:
        if not 0 <= layer < self.layout.num_layers:
            raise IndexError(f"layer must be in [0, {self.layout.num_layers})")
