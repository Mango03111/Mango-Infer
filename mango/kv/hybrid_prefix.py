"""Sparse checkpoints joining attention pages with recurrent model state."""

from collections import Counter, OrderedDict
from dataclasses import dataclass

from mango.kv.cache_manager import KVManager
from mango.kv.recurrent_state import RecurrentStatePool

PageRefs = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    pages: PageRefs
    slot: int


class HybridPrefixCache:
    """Index complete checkpoints, including the exact pages that produced them.

    Both prefix modes use the same sparse exact-token index for hybrid models.
    A checkpoint owns cache references to its whole page chain. Several
    checkpoints may retain a page, while requests hold independent live refs.
    All device copies are enqueued on the same stream as model execution.
    """

    def __init__(self, manager: KVManager, state: RecurrentStatePool):
        if state.snapshot_slots < 1:
            raise ValueError("hybrid prefix cache requires at least one snapshot slot")
        self.manager = manager
        self.state = state
        first = state.snapshot_start
        self._free = list(reversed(range(first, first + state.snapshot_slots)))
        self._entries: OrderedDict[tuple[int, ...], _Checkpoint] = OrderedDict()
        self._by_pages: dict[PageRefs, tuple[int, ...]] = {}
        self._lengths: Counter[int] = Counter()
        self._holds: Counter[int] = Counter()
        self.evictions = 0
        self.snapshot_evictions = 0

    def match(self, tokens: tuple[int, ...]) -> PageRefs:
        # Always recompute at least the final prompt token.
        for length in sorted(self._lengths, reverse=True):
            if length < len(tokens) and (entry := self._entries.get(tokens[:length])):
                return entry.pages
        return ()

    def touch(self, refs: PageRefs) -> None:
        self._entries.move_to_end(self._by_pages[refs])

    def restore(self, refs: PageRefs, slot: int) -> None:
        entry = self._entries[self._by_pages[refs]]
        self.state.copy_slot(entry.slot, slot)

    def publish(self, tokens: tuple[int, ...], table: tuple[int, ...], end: int, slot: int) -> None:
        count, tail = divmod(end, self.manager.block_size)
        if count == 0 or tail or end > len(tokens):
            return
        key = tokens[:end]
        if key in self._entries:
            self._entries.move_to_end(key)
            return
        if not self._free:
            self.evictions += self._remove(next(iter(self._entries)))
            self.snapshot_evictions += 1
        pages = tuple((bid, self.manager.get(bid).version) for bid in table[:count])
        destination = self._free[-1]
        self.state.copy_slot(slot, destination)
        self._free.pop()
        for bid, _ in pages:
            if not self._holds[bid]:
                self.manager.retain(bid)
            self._holds[bid] += 1
        self._entries[key] = _Checkpoint(pages, destination)
        self._by_pages[pages] = key
        self._lengths[end] += 1

    def _remove(self, key: tuple[int, ...]) -> int:
        entry = self._entries.pop(key)
        del self._by_pages[entry.pages]
        self._free.append(entry.slot)
        length = len(key)
        self._lengths[length] -= 1
        if not self._lengths[length]:
            del self._lengths[length]
        freed = 0
        for bid, _ in entry.pages:
            self._holds[bid] -= 1
            if not self._holds[bid]:
                del self._holds[bid]
                freed += self.manager.discard_cached(bid)
        return freed

    def reclaim(self, needed: int) -> None:
        free = self.manager.free_blocks
        if free >= needed:
            return
        cold = set(self.manager.evictable_blocks)
        if needed > free + len(cold):
            raise MemoryError("insufficient unreferenced KV pages")
        # Do not drop checkpoints that can only release live pages. A cold
        # shared page becomes free after its last retaining checkpoint drops.
        for key, entry in tuple(self._entries.items()):
            if any(bid in cold for bid, _ in entry.pages):
                freed = self._remove(key)
                free += freed
                self.evictions += freed
                self.snapshot_evictions += 1
                if free >= needed:
                    break

    def clear(self) -> None:
        for key in tuple(self._entries):
            self._remove(key)

    @property
    def cached_blocks(self) -> int:
        return len(self._holds)

    @property
    def cached_snapshots(self) -> int:
        return len(self._entries)
