import torch
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

from mango.compute.layers.moe import SparseMoEBlock


def test_sparse_moe_matches_transformers_reference() -> None:
    torch.manual_seed(31)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=6,
        moe_intermediate_size=12,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
    )
    reference = Qwen3MoeSparseMoeBlock(config).eval()
    candidate = SparseMoEBlock(config).eval()
    with torch.no_grad():
        gate_weight = torch.randn_like(reference.gate.weight) * 0.02
        gate_up_weight = torch.randn_like(reference.experts.gate_up_proj) * 0.02
        down_weight = torch.randn_like(reference.experts.down_proj) * 0.02
        reference.gate.weight.copy_(gate_weight)
        reference.experts.gate_up_proj.copy_(gate_up_weight)
        reference.experts.down_proj.copy_(down_weight)
        candidate.router.gate.weight.copy_(gate_weight)
        candidate.experts.gate_up_weight.copy_(gate_up_weight)
        candidate.experts.down_weight.copy_(down_weight)

    hidden_states = torch.randn(2, 5, config.hidden_size)
    with torch.inference_mode():
        expected = reference(hidden_states)
        actual = candidate(hidden_states)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
