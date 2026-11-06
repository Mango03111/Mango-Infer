import pytest

from mango.kv import KVBlockState, KVLayout, KVManager


def test_kv_manager_allocates_registers_and_releases_blocks() -> None:
    manager = KVManager(num_blocks=2, block_size=4)
    blocks = manager.allocate("req-1", 1)
    block = blocks[0]
    assert manager.free_blocks == 1
    assert block.state == KVBlockState.ALLOCATED

    manager.mark_ready([block.block_id])
    manager.register_prefix((1, 2, 3, 4), block.block_id)
    assert manager.lookup_prefix((1, 2, 3, 4)) == block

    manager.release("req-1")
    assert manager.free_blocks == 2
    assert manager.lookup_prefix((1, 2, 3, 4)) is None


def test_kv_manager_reports_exhaustion() -> None:
    manager = KVManager(num_blocks=1)
    manager.allocate("req-1", 1)
    with pytest.raises(MemoryError):
        manager.allocate("req-2", 1)


def test_kv_layout_computes_block_bytes() -> None:
    layout = KVLayout(num_layers=2, num_kv_heads=4, head_size=8, block_size=16)
    assert layout.bytes_per_token == 2 * 2 * 4 * 8 * 2
    assert layout.bytes_per_block == layout.bytes_per_token * 16
