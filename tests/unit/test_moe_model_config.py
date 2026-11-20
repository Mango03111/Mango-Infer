from pathlib import Path

import pytest
from transformers import Qwen3MoeConfig

from mango.models import ModelConfig

MOE_MODEL_PATH = Path("/home/antl/llm_model/Qwen3-30B-A3B")


def test_model_config_exposes_moe_metadata(tmp_path: Path):
    Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
    ).save_pretrained(tmp_path)
    config = ModelConfig(tmp_path)
    assert config.is_moe
    assert config.model_type == "qwen3_moe"
    assert config.num_experts == 4
    assert config.num_experts_per_tok == 2


def test_model_config_rejects_missing_config(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ModelConfig(tmp_path)


@pytest.mark.skipif(not (MOE_MODEL_PATH / "config.json").is_file(), reason="local MoE checkpoint is unavailable")
def test_model_config_reads_local_qwen3_moe_metadata():
    config = ModelConfig(MOE_MODEL_PATH)
    assert config.is_moe
    assert config.model_type == "qwen3_moe"
    assert config.num_experts == 128
    assert config.num_experts_per_tok == 8
