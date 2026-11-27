import torch

from mango.kv.cache_manager import KVManager
from mango.kv.hybrid_prefix import HybridPrefixCache
from mango.kv.recurrent_state import RecurrentLayout, RecurrentStatePool


def test_hybrid_cache_prefers_longest_live_checkpoint_and_evicts_atomically():
    state = RecurrentStatePool(
        RecurrentLayout(1, 2, 1, 1, 2, 2), 2, device="cpu", dtype=torch.float32, snapshot_slots=2,
    )
    manager = KVManager(4, block_size=2)
    prefix = HybridPrefixCache(manager, state)
    slot = state.acquire("source")
    pages = tuple(block.block_id for block in manager.allocate("source", 2))
    state.conv[:, slot].fill_(11)
    state.recurrent[:, slot].fill_(13)
    prefix.publish((1, 2, 3, 4), pages, 2, slot)
    state.conv[:, slot].fill_(31)
    state.recurrent[:, slot].fill_(37)
    prefix.publish((1, 2, 3, 4), pages, 4, slot)
    manager.release("source")
    state.release("source")
    short = prefix.match((1, 2, 3, 4))
    long = prefix.match((1, 2, 3, 4, 5))
    assert short == long[:1]
    manager.acquire("live", short)
    prefix.touch(short)
    recovered = state.acquire("live", zero=False)
    prefix.restore(short, recovered)
    assert torch.all(state.conv[:, recovered] == 11)
    assert torch.all(state.recurrent[:, recovered] == 13)
    slot = state.acquire("other")
    other = tuple(block.block_id for block in manager.allocate("other", 2))
    prefix.publish((6, 7, 8, 9), other, 4, slot)
    assert prefix.snapshot_evictions == 1
    assert manager.free_blocks == 1  # Longer checkpoint was LRU; its shared first page survives.
    assert prefix.match((1, 2, 3, 4, 5)) == short
    manager.release("other")
    prefix.reclaim(3)
    assert prefix.match((6, 7, 8, 9, 10)) == ()
    assert prefix.match((1, 2, 3, 4, 5)) == short
    assert manager.free_blocks == 3
    prefix.clear()
    assert prefix.cached_snapshots == prefix.cached_blocks == 0
    assert manager.free_blocks == 3  # A live ref holds the page independently of the checkpoint.
    manager.release("live")
    assert manager.free_blocks == 4
    recycled = manager.allocate("reused", 1)[0]
    assert (recycled.block_id, recycled.version) != short[0]
    assert prefix.match((1, 2, 3, 4, 5)) == ()
