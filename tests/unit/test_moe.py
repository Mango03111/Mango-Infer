import torch
from transformers import Qwen3MoeConfig

from mango.compute.layers.moe import (
    SparseMoEBlock,
    SwiGLUExperts,
    combine_tokens,
    dispatch_tokens,
    route_experts,
)
from mango.models.architectures.qwen3.moe import Qwen3MoeSpec, is_sparse_layer


def tiny_moe_config():
    return Qwen3MoeConfig(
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
        norm_topk_prob=True,
    )


def test_route_experts_returns_sorted_topk_weights():
    logits = torch.tensor([[0.0, 4.0, 1.0, 2.0], [3.0, 0.0, 2.0, 1.0]])
    result = route_experts(logits, 2)
    assert result.expert_ids.tolist() == [[1, 3], [0, 2]]
    torch.testing.assert_close(result.weights.sum(dim=-1), torch.ones(2))


def test_dispatch_and_combine_restore_token_order():
    hidden = torch.arange(3 * 2, dtype=torch.float32).reshape(3, 2)
    ids = torch.tensor([[1, 0], [1, 2], [0, 2]])
    weights = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.2, 0.8]])
    packed, plan = dispatch_tokens(hidden, ids, weights)
    restored = combine_tokens(packed, plan)
    expected = (hidden[:, None, :] * weights[:, :, None]).sum(dim=1)
    torch.testing.assert_close(restored, expected)


def test_experts_match_manual_reference():
    torch.manual_seed(11)
    experts = SwiGLUExperts(3, 4, 5)
    hidden = torch.randn(7, 4)
    ids = torch.tensor([0, 2, 1, 2, 0, 1, 2])
    actual = experts(hidden, ids)
    expected = torch.empty_like(hidden)
    for expert in range(3):
        rows = torch.where(ids == expert)[0]
        gate, up = torch.nn.functional.linear(
            hidden[rows], experts.gate_up_weight[expert]
        ).chunk(2, dim=-1)
        expected[rows] = torch.nn.functional.linear(
            torch.nn.functional.silu(gate) * up,
            experts.down_weight[expert],
        )
    torch.testing.assert_close(actual, expected)


def test_sparse_moe_block_supports_2d_and_3d_inputs():
    torch.manual_seed(12)
    config = tiny_moe_config()
    block = SparseMoEBlock(config)
    two_d = torch.randn(5, config.hidden_size)
    three_d = two_d.reshape(1, 5, config.hidden_size)
    output_2d = block(two_d)
    output_3d = block(three_d)
    assert output_2d.shape == two_d.shape
    torch.testing.assert_close(output_3d, output_2d.reshape_as(output_3d))


def test_qwen3_moe_spec_and_sparse_layer_cadence():
    config = tiny_moe_config()
    spec = Qwen3MoeSpec.from_config(config)
    assert spec.num_experts == 4
    assert spec.num_experts_per_tok == 2
    assert is_sparse_layer(config, 0)
