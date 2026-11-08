from pathlib import Path

import pytest

from mango.models import ModelConfig, ModelRegistry, Tokenizer


MODEL_PATH = Path("/home/antl/llm_model/Qwen3-0.6B")


def test_model_registry_rejects_missing_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelRegistry().resolve(tmp_path)


@pytest.mark.skipif(not MODEL_PATH.is_dir(), reason="local Qwen3 checkpoint is unavailable")
def test_model_config_reads_qwen_metadata() -> None:
    config = ModelConfig(MODEL_PATH)
    assert config.model_type == "qwen3"
    assert config.hidden_size > 0
    assert config.num_hidden_layers > 0
    assert config.num_key_value_heads <= config.num_attention_heads


@pytest.mark.skipif(not MODEL_PATH.is_dir(), reason="local Qwen3 checkpoint is unavailable")
def test_tokenizer_uses_chat_template_for_generation_prompt() -> None:
    tokenizer = Tokenizer.from_pretrained(str(MODEL_PATH))
    messages = [{"role": "user", "content": "你好，请解释 KV Cache。"}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False)
    token_ids = tokenizer.encode_chat(messages)

    assert isinstance(rendered, str)
    assert "<|im_start|>user" in rendered
    assert "<|im_start|>assistant" in rendered
    assert token_ids
