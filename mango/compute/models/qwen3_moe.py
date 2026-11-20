"""Qwen3-MoE model metadata and layer construction helpers.

The full paged-attention model adapter will be added after the MoE execution
path is validated. This module keeps Qwen3-MoE-specific configuration rules
out of the generic MoE layers.
"""

from __future__ import annotations

from dataclasses import dataclass

from mango.compute.layers.moe import SparseMoEBlock


@dataclass(frozen=True, slots=True)
class Qwen3MoeSpec:
    """Validated architecture fields needed by the local MoE block."""

    hidden_size: int
    num_hidden_layers: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    shared_expert_intermediate_size: int = 0

    @classmethod
    def from_config(cls, config) -> Qwen3MoeSpec:
        if str(config.model_type) != "qwen3_moe":
            raise ValueError(f"expected qwen3_moe config, got {config.model_type!r}")
        spec = cls(
            hidden_size=int(config.hidden_size),
            num_hidden_layers=int(config.num_hidden_layers),
            num_experts=int(config.num_experts),
            num_experts_per_tok=int(config.num_experts_per_tok),
            moe_intermediate_size=int(config.moe_intermediate_size),
            norm_topk_prob=bool(getattr(config, "norm_topk_prob", True)),
            shared_expert_intermediate_size=int(
                getattr(config, "shared_expert_intermediate_size", 0) or 0
            ),
        )
        if not 1 <= spec.num_experts_per_tok <= spec.num_experts:
            raise ValueError("num_experts_per_tok must be in [1, num_experts]")
        return spec

    def make_block(self) -> SparseMoEBlock:
        """Build the reusable local MoE block for this architecture."""

        return SparseMoEBlock(self)


def is_sparse_layer(config, layer_index: int) -> bool:
    """Apply Qwen's sparse-layer cadence to a decoder layer index."""

    if layer_index in (getattr(config, "mlp_only_layers", None) or []):
        return False
    if int(getattr(config, "num_experts", 0) or 0) <= 0:
        return False
    step = int(getattr(config, "decoder_sparse_step", 1) or 1)
    return (layer_index + 1) % step == 0
