"""Safetensors header and slice checks shared by model families."""

import pytest
import torch
from safetensors.torch import save_file

from mango.models.loaders.safetensors import (
    checkpoint_tensor_files,
    checkpoint_tensor_shapes,
    open_shard,
    read_tensor,
)


def test_checkpoint_slice_and_duplicate_shards(tmp_path):
    tensor = torch.arange(12).reshape(3, 4)
    shard = tmp_path / "first.safetensors"
    save_file({"weight": tensor}, shard)
    assert checkpoint_tensor_files(tmp_path) == {"weight": shard}
    assert checkpoint_tensor_shapes(tmp_path) == {"weight": (3, 4)}
    with open_shard(shard) as handle:
        selection = (slice(None), slice(2, 4))
        assert torch.equal(read_tensor(handle, "weight", (3, 4), selection), tensor[:, 2:4])
        with pytest.raises(ValueError, match="checkpoint shape mismatch for weight"):
            read_tensor(handle, "weight", (4, 3), selection)
    save_file({"weight": tensor}, tmp_path / "second.safetensors")
    with pytest.raises(ValueError, match="duplicate checkpoint parameter: weight"):
        checkpoint_tensor_files(tmp_path)
