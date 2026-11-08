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
