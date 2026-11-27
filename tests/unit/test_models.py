from pathlib import Path

import pytest
from transformers import LlamaConfig, PretrainedConfig, Qwen3Config

from mango.engine import EngineArgs, SingleGPUWorker
from mango.engine.dp_engine import DataParallelEngine
from mango.models import ModelConfig, ModelRegistry, Tokenizer

MODEL_PATH = Path("/home/antl/llm_model/Qwen3-0.6B")


def test_model_registry_rejects_missing_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelRegistry().resolve(tmp_path)


def test_registry_matches_declared_architecture_or_known_legacy_type() -> None:
    registry = ModelRegistry()
    assert registry.resolve_architecture("qwen3", ()).hf_architecture == "Qwen3ForCausalLM"
    assert registry.resolve_architecture(
        "qwen3_moe", ("Qwen3MoeForCausalLM",)
    ).supports_fp8 is False
    with pytest.raises(ValueError, match="unsupported native model architecture"):
        registry.resolve_architecture("qwen3", ("Qwen3MoeForCausalLM",))


def test_model_config_reads_nested_text_metadata(tmp_path: Path) -> None:
    Qwen3Config().save_pretrained(tmp_path)
    config = ModelConfig(tmp_path)
    config.hf_config = PretrainedConfig(
        text_config=Qwen3Config(hidden_size=128, num_hidden_layers=2),
        architectures=["WrapperForConditionalGeneration"],
    )
    assert config.architectures == ("WrapperForConditionalGeneration",)
    assert (config.hidden_size, config.num_hidden_layers) == (128, 2)


def test_worker_rejects_unknown_architecture_without_weights(tmp_path: Path) -> None:
    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="unsupported native model architecture.*LlamaForCausalLM"):
        SingleGPUWorker.from_engine_args(EngineArgs(model=str(tmp_path), device="cpu"))


def test_online_dp_rejects_unknown_architecture_before_starting_replicas(tmp_path: Path) -> None:
    import asyncio

    LlamaConfig().save_pretrained(tmp_path)
    engine = DataParallelEngine(EngineArgs(model=str(tmp_path), device="cpu", data_parallel_size=2))
    with pytest.raises(ValueError, match="unsupported native model architecture"):
        asyncio.run(engine._start())
    assert engine._replicas == []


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


def test_unregistered_model_can_use_transformers_reference(tmp_path: Path) -> None:
    import torch
    from transformers import LlamaForCausalLM

    from mango.compute.model_runner import ModelRunner
    from mango.compute.runtime import SingleGPURuntime

    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    runner = ModelRunner.from_pretrained(tmp_path, device="cpu")
    assert runner.forward(torch.tensor([[1, 2]])).logits.shape == (1, 2, 32)
    with pytest.raises(ValueError, match="unsupported native model architecture.*LlamaForCausalLM"):
        SingleGPURuntime(runner)
