"""Small deterministic checkpoints for execution tests."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from mango.compute.model_runner import ModelRunner
from mango.models import ModelConfig


@pytest.fixture
def tiny_dense_runner(tmp_path):
    torch.manual_seed(71)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    config.save_pretrained(tmp_path)
    model = Qwen3ForCausalLM(config).eval()
    return ModelRunner(ModelConfig(tmp_path, dtype="float32"), device="cpu", model=model)
