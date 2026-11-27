from pathlib import Path

import pytest
from transformers import Qwen3MoeConfig

from mango.compute import ModelRunner
from mango.models import ModelConfig
from mango.models.architectures.qwen3.moe_checkpoint import (
    parse_expert_tensor_name,
    validate_expert_tensor_names,
    validate_qwen3_moe_checkpoint,
)

MODEL_PATH = Path("/home/antl/llm_model/Qwen3-30B-A3B")


def test_reference_runner_validates_qwen3_moe_weights(tmp_path):
    Qwen3MoeConfig(num_hidden_layers=2, num_experts=4, head_dim=8).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="checkpoint is missing .* expected tensors"):
        ModelRunner.from_pretrained(tmp_path, device="cpu")


def test_parse_fused_qwen3_moe_expert_weights():
    parsed = parse_expert_tensor_name("model.layers.3.mlp.experts.gate_up_proj")
    assert parsed is not None
    assert parsed.layer == 3
    assert parsed.fused
    assert parsed.projection == "gate_up_proj"


def test_parse_split_expert_weights():
    parsed = parse_expert_tensor_name("model.layers.3.mlp.experts.7.down_proj.weight")
    assert parsed is not None
    assert parsed.layer == 3
    assert parsed.expert == 7
    assert parsed.projection == "down_proj"
    assert not parsed.fused


def test_validate_expert_tensor_names_rejects_invalid_expert():
    with pytest.raises(ValueError, match="out of range"):
        validate_expert_tensor_names(
            ["model.layers.0.mlp.experts.4.down_proj.weight"],
            num_hidden_layers=2,
            num_experts=4,
        )


def test_validate_expert_tensor_names_tracks_fused_and_split_coverage():
    coverage = validate_expert_tensor_names(
        [
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.down_proj",
            "model.layers.1.mlp.experts.2.gate_proj.weight",
        ],
        num_hidden_layers=2,
        num_experts=4,
    )
    assert coverage[0] == {"gate_up_proj", "down_proj"}
    assert coverage[1] == {"2:gate_proj"}


@pytest.mark.skipif(
    not (MODEL_PATH / "model-00016-of-00016.safetensors").is_file(),
    reason="local Qwen3-MoE checkpoint is unavailable",
)
def test_validate_complete_local_qwen3_moe_checkpoint():
    config = ModelConfig(MODEL_PATH)
    result = validate_qwen3_moe_checkpoint(MODEL_PATH, config.hf_config)
    assert result.shard_count == 16
    assert result.tensor_count == result.expected_tensors == 18867
    assert result.expert_layers == 48
    assert result.expert_tensors == 48 * 128 * 3
