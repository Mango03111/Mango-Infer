"""Logical KV block allocation and prefix lookup."""

from __future__ import annotations

from collections import defaultdict

from mango.kv.block import KVBlock, KVBlockState


class KVManager:
    """Owns block metadata while leaving storage to the compute backend."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self._blocks = {
            block_id: KVBlock(block_id, block_id * block_size, (block_id + 1) * block_size)
            for block_id in range(num_blocks)
        }
        self._prefix_index: dict[tuple[int, ...], int] = {}
        self._request_blocks: defaultdict[str, set[int]] = defaultdict(set)

    def allocate(self, request_id: str, num_blocks: int) -> list[KVBlock]:
        if not request_id:
            raise ValueError("request_id must not be empty")
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        free = [block for block in self._blocks.values() if block.state == KVBlockState.FREE]
        if len(free) < num_blocks:
            raise MemoryError(f"insufficient KV blocks: requested={num_blocks}, free={len(free)}")
        selected = free[:num_blocks]
        for block in selected:
            block.owner = request_id
            block.state = KVBlockState.ALLOCATED
            self._request_blocks[request_id].add(block.block_id)
        return selected

    def mark_ready(self, block_ids: list[int] | tuple[int, ...]) -> None:
        for block_id in block_ids:
            block = self.get(block_id)
            if block.state not in {KVBlockState.ALLOCATED, KVBlockState.TRANSFERRING}:
                raise ValueError(f"block {block_id} is not allocated or transferring")
            block.state = KVBlockState.READY
            block.version += 1

    def mark_transferring(self, block_ids: list[int] | tuple[int, ...]) -> None:
        for block_id in block_ids:
            block = self.get(block_id)
            if block.state != KVBlockState.READY:
                raise ValueError(f"block {block_id} is not ready")
            block.state = KVBlockState.TRANSFERRING

    def release(self, request_id: str) -> None:
        for block_id in self._request_blocks.pop(request_id, set()):
            block = self.get(block_id)
            block.owner = None
            block.location = "local"
            block.state = KVBlockState.FREE
            block.checksum = None
            self._remove_prefix_entries(block_id)

    def register_prefix(self, token_ids: tuple[int, ...], block_id: int) -> None:
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        block = self.get(block_id)
        if block.state != KVBlockState.READY:
            raise ValueError("only ready blocks can be registered")
        self._prefix_index[token_ids] = block_id

    def lookup_prefix(self, token_ids: tuple[int, ...]) -> KVBlock | None:
        block_id = self._prefix_index.get(token_ids)
        return self.get(block_id) if block_id is not None else None

    def get(self, block_id: int) -> KVBlock:
        try:
            return self._blocks[block_id]
        except KeyError as exc:
            raise KeyError(f"unknown block_id: {block_id}") from exc

    @property
    def free_blocks(self) -> int:
        return sum(block.state == KVBlockState.FREE for block in self._blocks.values())

    def _remove_prefix_entries(self, block_id: int) -> None:
        self._prefix_index = {
            token_ids: value for token_ids, value in self._prefix_index.items() if value != block_id
        }
