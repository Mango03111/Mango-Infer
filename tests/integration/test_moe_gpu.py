import pytest
import torch
from transformers import Qwen3MoeConfig

from mango.compute.layers.moe import SparseMoEBlock


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_sparse_moe_block_gpu_matches_cpu_reference():
    torch.manual_seed(23)
    config = Qwen3MoeConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
    )
    cpu_block = SparseMoEBlock(config).float().eval()
    gpu_block = SparseMoEBlock(config).float().cuda().eval()
    gpu_block.load_state_dict(cpu_block.state_dict())
    hidden = torch.randn(12, config.hidden_size)
    with torch.inference_mode():
        expected = cpu_block(hidden)
        actual = gpu_block(hidden.cuda()).cpu()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_sparse_moe_block_gpu_runs_prefill_and_decode_shapes():
    config = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        moe_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=64,
    )
    block = SparseMoEBlock(config).half().cuda().eval()
    with torch.inference_mode():
        prefill = block(torch.randn(16, config.hidden_size, device="cuda", dtype=torch.float16))
        decode = block(torch.randn(1, config.hidden_size, device="cuda", dtype=torch.float16))
    assert prefill.shape == (16, config.hidden_size)
    assert decode.shape == (1, config.hidden_size)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_native_moe_runtime_gpu_prefill_and_decode():
    from transformers import Qwen3MoeForCausalLM

    from mango.compute.model_runner import ModelRunner
    from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
    from mango.models import ModelConfig

    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    model_config = object.__new__(ModelConfig)
    model_config.model = "tiny-moe"
    model_config.dtype = "float16"
    model_config.trust_remote_code = False
    model_config.hf_config = config
    model_config.model_path = None
    runner = ModelRunner(
        model_config,
        device="cuda",
        model=Qwen3MoeForCausalLM(config).half().eval(),
    )
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=64,
            block_size=4,
            num_blocks=16,
            max_batch_size=2,
            token_budget=8,
        ),
    )
    request = runtime.add_request([1, 2, 3], max_new_tokens=2, ignore_eos=True)
    runtime.run()
    assert len(request.generated_ids) == 2
    assert request.finish_reason == "length"
    assert runtime.pool.manager.free_blocks == 16
    runtime.close()
