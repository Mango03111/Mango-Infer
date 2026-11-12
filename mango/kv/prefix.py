"""Block-aligned local prefix indexes with exact-token verification."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from mango.kv.cache_manager import KVManager


@dataclass(eq=False, slots=True)
class _Node:
    block_id: int = -1
    version: int = 0
    tokens: tuple[int, ...] = ()
    digest: bytes = b""
    parent: _Node | None = None
    children: dict[tuple[int, ...], _Node] = field(default_factory=dict)
    accessed: int = 0
    token_start: int = 0

    @property
    def token_end(self) -> int:
        return self.token_start + len(self.tokens)


def block_digest(parent: bytes, tokens: tuple[int, ...]) -> bytes:
    return hashlib.sha256(parent + b"".join(t.to_bytes(8, "little") for t in tokens)).digest()


class PrefixCache:
    """Index immutable full pages; request references live in KVManager.

    Hash uses chained digests and exact parent/token checks, including on hash
    collisions. Radix traverses a block-aligned token radix tree; edges contain
    one full block. Both use page references with allocation generations.
    Lookup is read-only so repeated scheduling snapshots are deterministic.
    """

    def __init__(self, manager: KVManager, backend: str = "none"):
        if backend not in {"none", "hash", "radix"}:
            raise ValueError("prefix_backend must be none, hash or radix")
        self.manager = manager
        self.backend = backend
        self.root = _Node()
        self._hash: dict[bytes, list[_Node]] = {}
        self._pages: dict[int, _Node] = {}
        self._clock = 0
        self.evictions = 0

    def _find(self, parent, tokens, digest):
        if self.backend == "radix":
            return parent.children.get(tokens)
        return next(
            (n for n in self._hash.get(digest, ()) if n.parent is parent and n.tokens == tokens),
            None,
        )

    def match(self, tokens: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
        """Leave at least the final prompt token for logits reconstruction."""
        if self.backend == "none":
            return ()
        node = self.root
        refs = []
        size = self.manager.block_size
        for start in range(0, (len(tokens) - 1) // size * size, size):
            chunk = tokens[start : start + size]
            found = self._find(node, chunk, block_digest(node.digest, chunk))
            if found is None:
                break
            block = self.manager.get(found.block_id)
            if block.version != found.version or not self.manager.is_cached(found.block_id):
                raise RuntimeError("prefix index contains a recycled KV page")
            refs.append((found.block_id, found.version))
            node = found
        return tuple(refs)

    def touch(self, refs):
        self._clock += 1
        for block_id, _ in refs:
            self._pages[block_id].accessed = self._clock

    def publish(self, tokens: tuple[int, ...], table: tuple[int, ...], computed: int):
        if self.backend == "none":
            return
        size = self.manager.block_size
        full = min(computed, len(tokens)) // size
        parent = self.root
        self._clock += 1
        for index in range(full):
            chunk = tokens[index * size : (index + 1) * size]
            digest = block_digest(parent.digest, chunk)
            node = self._find(parent, chunk, digest)
            if node is None:
                block = self.manager.get(table[index])
                if block.block_id in self._pages:
                    raise RuntimeError("physical page already indexed under another prefix")
                node = _Node(
                    block.block_id,
                    block.version,
                    chunk,
                    digest,
                    parent,
                    token_start=parent.token_end,
                )
                parent.children[chunk] = node
                self._pages[block.block_id] = node
                if self.backend == "hash":
                    self._hash.setdefault(digest, []).append(node)
                self.manager.retain(block.block_id)
            node.accessed = self._clock
            parent = node

    def _remove(self, node):
        # Invalidate descendants too: a surviving suffix must never identify a
        # prefix whose ancestor page has been recycled. Live page refs survive.
        stack = [node]
        nodes = []
        while stack:
            current = stack.pop()
            nodes.append(current)
            stack.extend(current.children.values())
        freed = 0
        for current in reversed(nodes):
            self._pages.pop(current.block_id)
            if self.backend == "hash":
                bucket = self._hash[current.digest]
                bucket.remove(current)
                if not bucket:
                    del self._hash[current.digest]
            freed += self.manager.discard_cached(current.block_id)
            current.children.clear()
        node.parent.children.pop(node.tokens)
        return freed

    def reclaim(self, needed: int):
        """Free cold unreferenced pages, preferring leaves to preserve prefixes."""
        if needed > self.manager.free_blocks + len(self.manager.evictable_blocks):
            raise MemoryError("insufficient unreferenced KV pages")
        while self.manager.free_blocks < needed:
            cold = [n for n in self._pages.values() if self.manager.get(n.block_id).ref_count == 0]
            if not cold:
                raise MemoryError("insufficient unreferenced KV pages")
            leaves = [n for n in cold if not n.children]
            victim = min(leaves or cold, key=lambda n: (n.accessed, n.block_id))
            self.evictions += self._remove(victim)

    def clear(self):
        for node in tuple(self.root.children.values()):
            self._remove(node)

    @property
    def cached_blocks(self):
        return len(self._pages)
