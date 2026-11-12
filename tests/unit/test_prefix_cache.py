"""Cache indexing, exact matching and shared physical-page lifetimes."""

import pytest
import torch

from mango.kv import KVLayout, PagedKVCache
from mango.kv.cache_manager import KVManager
from mango.kv.prefix import PrefixCache


def pool(backend, blocks=8):
    return PagedKVCache(
        KVLayout(1, 1, 2, 2, "float32"), blocks, dtype=torch.float32, prefix_backend=backend
    )


def publish(cache, name, tokens):
    table = cache.reserve(name, len(tokens))
    keys = torch.tensor([[float(t), float(t)] for t in tokens]).reshape(-1, 1, 2)
    cache.write(0, table, keys, keys + 1)
    cache.prefix.publish(tuple(tokens), table, len(tokens))
    return table


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_shared_prefix_survives_producer_and_one_consumer_release(backend):
    cache = pool(backend)
    tokens = (1, 2, 3, 4, 5)
    table = publish(cache, "producer", tokens)
    refs = cache.prefix.match(tokens)
    assert [bid for bid, _ in refs] == list(table[:2])
    cache.attach_prefix("one", refs)
    cache.attach_prefix("two", refs)
    assert all(cache.manager.get(bid).ref_count == 3 for bid, _ in refs)
    cache.release("producer")
    cache.release("one")
    assert all(cache.manager.get(bid).ref_count == 1 for bid, _ in refs)
    keys, values = cache.read(0, cache.table("two"), 4)
    assert keys[:, 0, 0].tolist() == [1, 2, 3, 4]
    assert values[:, 0, 0].tolist() == [2, 3, 4, 5]
    with pytest.raises(ValueError, match="immutable prefix"):
        cache.write(0, cache.table("two"), keys, values)
    cache.release("two")
    assert cache.manager.free_blocks == 6
    assert len(cache.manager.evictable_blocks) == 2
    cache.prefix.clear()
    assert cache.manager.free_blocks == 8
    assert not cache.prefix.match(tokens)


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_block_aligned_fork_matching_and_final_token_recomputation(backend):
    cache = pool(backend)
    publish(cache, "seed", (1, 2, 3, 4, 5, 6))
    cache.release("seed")
    assert len(cache.prefix.match((1, 2, 3, 4, 5, 6))) == 2
    assert len(cache.prefix.match((1, 2, 3, 9, 5, 6))) == 1
    assert len(cache.prefix.match((1, 9, 3, 4, 5, 6))) == 0
    assert len(cache.prefix.match((1, 2))) == 0
    assert len(cache.prefix.match((1, 2, 3))) == 1
    assert not cache.prefix.match((1,))
    assert not cache.prefix.match(())


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_clear_invalidates_index_but_live_consumers_keep_their_pages(backend):
    cache = pool(backend, blocks=4)
    table = publish(cache, "producer", (1, 2, 3, 4))
    refs = cache.prefix.match((1, 2, 3, 4, 5))
    cache.attach_prefix("reader", refs)
    cache.release("producer")
    cache.prefix.clear()
    assert not cache.prefix.match((1, 2, 3, 4, 5))
    assert cache.manager.free_blocks == 2
    assert all(cache.manager.get(bid).ref_count == 1 for bid in table)
    assert cache.read(0, table, 4)[0][:, 0, 0].tolist() == [1, 2, 3, 4]
    cache.release("reader")
    assert cache.manager.free_blocks == 4
    with pytest.raises(ValueError, match="stale prefix"):
        cache.attach_prefix("late", refs)


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_eviction_recycles_pages_and_rejects_old_generation(backend):
    cache = pool(backend, blocks=3)
    publish(cache, "seed", (1, 2, 3, 4, 5, 6))
    cache.release("seed")
    old = cache.prefix.match((1, 2, 3, 4, 5, 6, 7))
    cache.reserve("unrelated", 6)
    assert cache.prefix.evictions == 3
    assert not cache.prefix.match((1, 2, 3, 4, 5))
    assert any(cache.manager.get(bid).version != version for bid, version in old)
    with pytest.raises(ValueError, match="stale prefix"):
        cache.attach_prefix("stale", old)
    cache.release("unrelated")
    assert cache.manager.free_blocks == 3
    assert not cache.prefix._pages and not cache.prefix._hash


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_eviction_cannot_reclaim_a_shared_pinned_page(backend):
    cache = pool(backend, blocks=3)
    publish(cache, "seed", (1, 2, 3, 4, 5, 6))
    cache.release("seed")
    refs = cache.prefix.match((1, 2, 3, 4, 5))
    cache.attach_prefix("pinned", refs)
    cache.reserve("other", 2)
    assert cache.prefix.evictions == 1  # Only the cold suffix.
    with pytest.raises(MemoryError, match="unreferenced"):
        cache.reserve("too-big", 2)
    assert [cache.manager.get(bid).ref_count for bid, _ in refs] == [1, 1]
    cache.release("other")
    cache.release("pinned")
    cache.prefix.clear()
    assert cache.manager.free_blocks == 3


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_hash_collision_never_aliases_tokens_or_parent_context(backend, monkeypatch):
    from mango.kv import prefix

    monkeypatch.setattr(prefix, "block_digest", lambda parent, tokens: b"collision")
    cache = pool(backend)
    first = publish(cache, "first", (1, 2, 5, 6))
    second = publish(cache, "second", (3, 4, 5, 6))
    assert [bid for bid, _ in cache.prefix.match((1, 2, 5, 6, 7))] == list(first)
    assert [bid for bid, _ in cache.prefix.match((3, 4, 5, 6, 7))] == list(second)
    assert len(cache.prefix.match((1, 2, 8, 9, 7))) == 1
    assert not cache.prefix.match((9, 2, 5, 6, 7))


def test_none_backend_retains_no_cache_pages():
    cache = pool("none")
    publish(cache, "seed", (1, 2, 3, 4))
    cache.release("seed")
    assert not cache.prefix.match((1, 2, 3, 4, 5))
    assert cache.manager.free_blocks == 8


def test_acquire_validates_entire_reference_list_atomically():
    cache = pool("hash")
    publish(cache, "seed", (1, 2, 3, 4))
    refs = cache.prefix.match((1, 2, 3, 4, 5))
    bad = (refs[0], (refs[1][0], refs[1][1] + 1))
    with pytest.raises(ValueError, match="stale"):
        cache.attach_prefix("bad", bad)
    assert all(cache.manager.get(bid).ref_count == 1 for bid, _ in refs)
    assert "bad" not in cache.manager._request_blocks
    with pytest.raises(ValueError, match="duplicate"):
        cache.attach_prefix("bad", (refs[0], refs[0]))


def test_invalid_backend_is_rejected():
    with pytest.raises(ValueError, match="prefix_backend"):
        PrefixCache(KVManager(4), "unknown")


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_evicting_ancestor_invalidates_live_descendant_index_but_preserves_kv(backend):
    cache = pool(backend, blocks=4)
    publish(cache, "original", (1, 2, 3, 4))
    live = publish(cache, "live", (1, 2, 5, 6))  # A duplicate physical parent.
    cache.release("original")
    assert len(cache.prefix.match((1, 2, 5, 6, 7))) == 2
    cache.reserve("pressure", 4)
    assert not cache.prefix.match((1, 2, 5, 6, 7))
    assert cache.read(0, live, 4)[0][:, 0, 0].tolist() == [1, 2, 5, 6]
    assert all(cache.manager.get(bid).ref_count == 1 for bid in live)
    cache.release("pressure")
    cache.release("live")
    assert cache.manager.free_blocks == 4


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_index_metadata_has_logical_token_ranges_and_allocation_generation(backend):
    cache = pool(backend)
    table = publish(cache, "one", (1, 2, 3, 4))
    for offset, block_id in enumerate(table):
        node = cache.prefix._pages[block_id]
        assert (node.token_start, node.token_end) == (offset * 2, offset * 2 + 2)
        assert node.version == cache.manager.get(block_id).version
        assert len(node.digest) == 32


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_impossible_allocation_does_not_evict_any_cache_pages(backend):
    cache = pool(backend, blocks=3)
    publish(cache, "seed", (1, 2, 3, 4))
    cache.release("seed")
    refs = cache.prefix.match((1, 2, 3))
    cache.attach_prefix("pinned", refs)
    cache.reserve("other", 2)
    before = cache.prefix.match((1, 2, 3, 4, 5))
    with pytest.raises(MemoryError, match="unreferenced"):
        cache.reserve("impossible", 4)
    assert cache.prefix.match((1, 2, 3, 4, 5)) == before
    assert cache.prefix.evictions == 0
