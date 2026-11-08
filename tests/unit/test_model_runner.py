from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from mango.compute import ModelRunner
from mango.models import ModelConfig

MODEL_PATH = Path("/home/antl/llm_model/Qwen3-0.6B")


def tiny_runner() -> ModelRunner:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    model_config = object.__new__(ModelConfig)
    model_config.model = "tiny"
    model_config.dtype = "float32"
    model_config.trust_remote_code = False
    model_config.hf_config = config
    model_config.model_path = Path(".")
    return ModelRunner(model_config, device="cpu", model=Qwen3ForCausalLM(config))


def test_model_runner_forward_and_greedy_generation() -> None:
    runner = tiny_runner()
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    output = runner.forward(input_ids)
    assert output.logits.shape == (1, 3, 64)
    generated = runner.generate(input_ids, max_new_tokens=2)
    assert len(generated) == 2


def test_model_runner_rejects_invalid_batch_shape() -> None:
    runner = tiny_runner()
    with pytest.raises(ValueError, match=r"shape \[1, sequence\]"):
        runner.generate(torch.ones((2, 3), dtype=torch.long))


@pytest.mark.skipif(not MODEL_PATH.is_dir(), reason="local Qwen3 checkpoint is unavailable")
def test_model_runner_loads_local_checkpoint() -> None:
    runner = ModelRunner.from_pretrained(MODEL_PATH, device="cpu")
    assert runner.model is not None
    assert runner.config.model_type == "qwen3"


def test_model_runner_rejects_incomplete_checkpoint(tiny_dense_runner, tmp_path):
    from safetensors.torch import load_file, save_file

    folder = tmp_path / "incomplete"
    tiny_dense_runner.model.save_pretrained(folder)
    weights_path = folder / "model.safetensors"
    weights = load_file(weights_path)
    del weights["model.layers.0.self_attn.q_proj.weight"]
    save_file(weights, weights_path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="incomplete or incompatible"):
        ModelRunner.from_pretrained(folder, device="cpu")
