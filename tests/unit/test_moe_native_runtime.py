import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.models import ModelConfig


def make_moe_runner() -> ModelRunner:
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
        norm_topk_prob=True,
    )
    model_config = object.__new__(ModelConfig)
    model_config.model = "tiny-moe"
    model_config.dtype = "float32"
    model_config.trust_remote_code = False
    model_config.hf_config = config
    model_config.model_path = None
    return ModelRunner(
        model_config,
        device="cpu",
        model=Qwen3MoeForCausalLM(config).eval(),
    )


def test_native_moe_prefill_logits_match_transformers():
    runner = make_moe_runner()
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
    request = runtime.add_request([1, 4, 8], max_new_tokens=2, ignore_eos=True)
    tensors, max_query, max_key = runtime._metadata([request], [3])
    with torch.inference_mode():
        actual = runtime.model.logits(
            runtime.model(*tensors, True, max_query, max_key)
        )[-1]
        expected = runner.model(
            input_ids=torch.tensor([[1, 4, 8]]), use_cache=False
        ).logits[0, -1]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    runtime.close()


def test_native_moe_generation_matches_transformers():
    runner = make_moe_runner()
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
    request = runtime.add_request([1, 2, 3], max_new_tokens=3, ignore_eos=True)
    runtime.run()
    expected = runner.generate(
        torch.tensor([[1, 2, 3]]), max_new_tokens=3, eos_token_id=None
    )
    assert tuple(request.generated_ids) == expected
    assert request.finish_reason == "length"
    assert runtime.pool.manager.free_blocks == 16
    runtime.close()


@pytest.mark.parametrize("backend, error", [
    ("auto", "Triton MoE Decode requires float16 or bfloat16"),
    ("torch", "MoE CUDA Graph requires the Triton MoE Decode backend"),
])
def test_invalid_moe_graph_backend_fails_before_loading_weights(monkeypatch, backend, error):
    runner = make_moe_runner()
    runner.model = None

    def unexpected_load():
        pytest.fail("unsupported CUDA Graph configuration attempted to load weights")

    monkeypatch.setattr(runner, "load", unexpected_load)
    with pytest.raises(ValueError, match=error):
        SingleGPURuntime(runner, RuntimeConfig(
            attention_backend="flash", cuda_graph=True, moe_decode_backend=backend,
        ))


def test_native_moe_prefill_traces_as_a_full_graph(monkeypatch):
    runner = make_moe_runner()
    config = RuntimeConfig(context_length=64, block_size=4, num_blocks=16, token_budget=8)
    eager = SingleGPURuntime(runner, config)
    compiled = SingleGPURuntime(runner, config)
    # Exercise Dynamo on CPU. The complete FlashAttention/Inductor path is covered
    # by the opt-in checkpoint benchmark on CUDA.
    monkeypatch.setattr(
        compiled,
        "prefill_forward",
        torch.compile(
            compiled.model,
            backend="eager",
            dynamic=True,
            fullgraph=True,
        ),
    )
    try:
        ids = [1, 4, 8]
        expected = eager.add_request(ids, max_new_tokens=3, ignore_eos=True)
        actual = compiled.add_request(ids, max_new_tokens=3, ignore_eos=True)
        eager.run()
        compiled.run()
        assert actual.generated_ids == expected.generated_ids
        assert len(actual.generated_ids) == 3
        assert compiled.pool.manager.free_blocks == config.num_blocks
    finally:
        eager.close()
        compiled.close()
