from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from mango.compute import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.models import ModelConfig


def test_runtime_accepts_moe_native_path():
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        moe_intermediate_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32,
    )
    model_config = object.__new__(ModelConfig)
    model_config.model = "tiny-moe"
    model_config.dtype = "float32"
    model_config.trust_remote_code = False
    model_config.hf_config = config
    model_config.model_path = None
    runner = ModelRunner(
        model_config,
        device="cpu",
        model=Qwen3MoeForCausalLM(config).eval(),
    )
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(context_length=32, block_size=4, num_blocks=8),
    )
    assert runtime.model.moe_layers[0] is not None
    runtime.close()
