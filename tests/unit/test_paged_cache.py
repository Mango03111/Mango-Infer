import torch

from mango.kv import KVLayout, PagedKVCache


def test_paged_cache_round_trips_keys_and_values() -> None:
    layout = KVLayout(num_layers=2, num_kv_heads=2, head_size=4, block_size=2)
    cache = PagedKVCache(layout, num_blocks=2, device="cpu", dtype=torch.float32)
    block_ids = cache.allocate("req-1", 3)
    keys = torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4)
    values = keys + 100
    cache.write(1, block_ids, keys, values)
    loaded_keys, loaded_values = cache.read(1, block_ids, 3)
    assert torch.equal(loaded_keys, keys)
    assert torch.equal(loaded_values, values)
    cache.release("req-1")
    assert cache.manager.free_blocks == 2


def test_paged_cache_grows_atomically_and_rejects_released_blocks():
    import pytest

    cache = PagedKVCache(KVLayout(1, 1, 2, block_size=2), 2)
    first = cache.allocate("one", 1)
    assert cache.reserve("one", 3)[0] == first[0]
    with pytest.raises(MemoryError):
        cache.reserve("two", 1)
    assert cache.manager.free_blocks == 0
    cache.release("one")
    with pytest.raises(ValueError, match="not allocated"):
        cache.read(0, first, 1)
    assert cache.manager.free_blocks == 2
