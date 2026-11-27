"""Regression tests for hybrid cache boundaries and request isolation."""

import pytest
import torch

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.engine.model_launch import validate_model_launch
from mango.models import ModelConfig
from mango.sampling import SamplingParams


@pytest.fixture
def checkpoint(tmp_path):
    qwen35 = pytest.importorskip("transformers.models.qwen3_5")
    config = qwen35.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        tie_word_embeddings=True, max_position_embeddings=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    torch.manual_seed(33)
    model = qwen35.Qwen3_5ForCausalLM(config).eval()
    model.save_pretrained(tmp_path)
    return ModelConfig(tmp_path, dtype="float32"), model


def _reference_chunk(query, key, value, *, g, beta, **kwargs):
    # Independent FP64 direct recurrence used when Transformers dispatches to
    # installed CUDA-only kernels even for a CPU checkpoint.
    q = query.double()
    k = key.double()
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / q.shape[-1]**0.5
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    state = q.new_zeros(q.shape[0], value.shape[-2], q.shape[-1], value.shape[-1])
    outputs = []
    for i in range(q.shape[1]):
        state = state * g[:, i, :, None, None].double().exp()
        delta = value[:, i] - torch.einsum("bhk,bhkv->bhv", k[:, i], state)
        state = state + torch.einsum("bhk,bhv->bhkv", k[:, i], delta * beta[:, i, :, None])
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, i], state))
    return torch.stack(outputs, dim=1).to(value), None


def test_hybrid_logits_and_mixed_chunked_batches(checkpoint, monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    monkeypatch.setattr(hf, "torch_chunk_gated_delta_rule", _reference_chunk)
    config, ref = checkpoint
    runtime = SingleGPURuntime(
        ModelRunner.from_pretrained(config, device="cpu", rank_local=True),
        RuntimeConfig(context_length=32, block_size=4, num_blocks=16, max_batch_size=2,
                      token_budget=3),
    )
    try:
        prompts = ([2, 3, 5, 7, 11, 13, 17, 19], [11, 12, 13, 14, 15])
        with torch.inference_mode():
            expected = []
            for prompt in prompts:
                values = torch.tensor([prompt])
                generated = []
                for _ in range(4):
                    token = ref(values, use_cache=False, logits_to_keep=1).logits.argmax(-1)
                    values = torch.cat((values, token), dim=1)
                    generated.append(token.item())
                expected.append(generated)
        runtime.eos.clear()
        requests = [runtime.add_request(prompt, max_new_tokens=4) for prompt in prompts]
        runtime.run()
        assert [request.generated_ids for request in requests] == expected
        assert runtime.pool.layout.num_layers == 1
        assert runtime.pool.manager.free_blocks == 16
        assert runtime._recurrent.free_slots == 2
        first = runtime.add_request(prompts[0], max_new_tokens=4)
        runtime.step()
        slot = first.recurrent_slot
        runtime.cancel(first.request_id)
        reused = runtime.add_request(prompts[1], max_new_tokens=4)
        runtime.step()
        assert reused.recurrent_slot == slot
        runtime.run()
        assert reused.generated_ids == expected[1]
        assert runtime._recurrent.free_slots == 2
    finally:
        runtime.close()


def test_hybrid_unsupported_modes_fail_at_launch(checkpoint):
    options = {"async_decode": True}
    config, _ = checkpoint
    with pytest.raises(ValueError, match="Qwen3.5 requires"):
        validate_model_launch(RuntimeConfig(context_length=32, **options), config, (torch.device("cpu"),))


def _runtime(config, **options):
    return SingleGPURuntime(
        ModelRunner.from_pretrained(config, device="cpu", rank_local=True),
        RuntimeConfig(context_length=32, block_size=4, **options),
    )


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_hybrid_prefix_restores_both_states_and_keeps_active_request_on_clear(checkpoint, backend):
    config, _ = checkpoint
    runtime = _runtime(config, prefix_backend=backend, token_budget=7, max_batch_size=2)
    runtime.eos.clear()
    prompt = list(range(2, 14))
    try:
        cold = runtime.add_request(prompt, max_new_tokens=6)
        runtime.run()
        assert runtime._hybrid_prefix.cached_snapshots == 2
        short = runtime.add_request(prompt, max_new_tokens=6)
        runtime.step()
        assert short.prefix_hit_tokens == 8
        runtime.clear_prefix_cache()
        runtime.run()
        assert short.generated_ids == cold.generated_ids
        assert runtime._recurrent.free_slots == 2
        assert runtime.pool.manager.free_blocks == runtime.config.num_blocks
        runtime.add_request(prompt, max_new_tokens=2)
        runtime.run()
        longer = runtime.add_request(prompt + [17, 18], max_new_tokens=4)
        other = runtime.add_request(prompt[:8] + [31, 30, 29], max_new_tokens=4)
        runtime.run()
        assert (longer.prefix_hit_tokens, other.prefix_hit_tokens) == (12, 8)
        runtime.clear_prefix_cache()
        for previous in (longer, other):
            replay = runtime.add_request(previous.prompt_ids, max_new_tokens=4)
            runtime.run()
            assert replay.prefix_hit_tokens == 0
            assert replay.generated_ids == previous.generated_ids
            runtime.clear_prefix_cache()
    finally:
        runtime.close()


@pytest.mark.parametrize("backend,clear_before_resume", [("radix", False), ("hash", True),
                                                        ("none", False)])
def test_hybrid_dynamic_preemption_replays_history_and_preserves_sampling(
    checkpoint, backend, clear_before_resume,
):
    config, _ = checkpoint
    runtime = _runtime(config, prefix_backend=backend, kv_policy="dynamic", num_blocks=8,
                       max_batch_size=1, token_budget=16)
    runtime.eos.clear()
    prompt = list(range(2, 11))
    kwargs = {"sampling_params": SamplingParams(max_new_tokens=10, temperature=0.8, seed=123)}
    try:
        reference = runtime.add_request(prompt, **kwargs)
        runtime.run()
        runtime.clear_prefix_cache()
        low = runtime.add_request(prompt, **kwargs)
        while len(low.generated_ids) < 4:
            runtime.step()
        high = runtime.add_request([20, 21, 22], max_new_tokens=2, priority=2)
        runtime.step()
        assert low.recurrent_slot is None
        assert low.preemptions == 1
        assert high.recurrent_slot is not None
        while not high.finished:
            runtime.step()
        if clear_before_resume:
            runtime.clear_prefix_cache()
        runtime.run()
        assert low.generated_ids == reference.generated_ids
        assert low.prefix_hit_tokens == (8 if backend == "radix" else 0)
        assert runtime.stats["recomputed_tokens"] == 12 - low.prefix_hit_tokens
        assert runtime._recurrent.free_slots == 1
        runtime.clear_prefix_cache()
        assert runtime.pool.manager.free_blocks == 8
    finally:
        runtime.close()
