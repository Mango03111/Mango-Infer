"""Weight-name utilities for Qwen3-MoE checkpoints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open

_FUSED_EXPERT = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<projection>gate_up_proj|down_proj)(?:\.weight)?$"
)
_SPLIT_EXPERT = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>gate_proj|up_proj|down_proj)\.weight$"
)


@dataclass(frozen=True, slots=True)
class ExpertTensor:
    layer: int
    expert: int | None
    projection: str
    fused: bool


@dataclass(frozen=True, slots=True)
class CheckpointValidation:
    """Metadata-only validation result for a local Qwen3-MoE checkpoint."""

    tensor_count: int
    shard_count: int
    expert_layers: int
    expert_tensors: int
    expected_tensors: int


def parse_expert_tensor_name(name: str) -> ExpertTensor | None:
    """Parse fused and split Qwen-style expert tensor names."""

    fused = _FUSED_EXPERT.fullmatch(name)
    if fused:
        return ExpertTensor(
            layer=int(fused.group("layer")),
            expert=None,
            projection=fused.group("projection"),
            fused=True,
        )
    split = _SPLIT_EXPERT.fullmatch(name)
    if split:
        return ExpertTensor(
            layer=int(split.group("layer")),
            expert=int(split.group("expert")),
            projection=split.group("projection"),
            fused=False,
        )
    return None


def checkpoint_tensor_names(model_path: str | Path) -> tuple[str, ...]:
    """Read tensor names from a local safetensors checkpoint without loading weights."""

    path = Path(model_path)
    names: set[str] = set()
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            names.update(handle.keys())
    return tuple(sorted(names))


def checkpoint_tensor_shapes(model_path: str | Path) -> dict[str, tuple[int, ...]]:
    """Read safetensors shapes without materializing any tensor data."""

    path = Path(model_path)
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    return shapes


def validate_expert_tensor_names(
    names: list[str] | tuple[str, ...],
    *,
    num_hidden_layers: int,
    num_experts: int,
) -> dict[int, set[str]]:
    """Return expert coverage and reject invalid expert ids or layer indices."""

    coverage: dict[int, set[str]] = {}
    for name in names:
        parsed = parse_expert_tensor_name(name)
        if parsed is None:
            continue
        if not 0 <= parsed.layer < num_hidden_layers:
            raise ValueError(f"expert tensor layer is out of range: {name}")
        if parsed.fused:
            coverage.setdefault(parsed.layer, set()).add(parsed.projection)
            continue
        assert parsed.expert is not None
        if not 0 <= parsed.expert < num_experts:
            raise ValueError(f"expert tensor id is out of range: {name}")
        coverage.setdefault(parsed.layer, set()).add(
            f"{parsed.expert}:{parsed.projection}"
        )
    return coverage


def validate_qwen3_moe_checkpoint(model_path: str | Path, config) -> CheckpointValidation:
    """Validate all Qwen3-MoE tensor names and expected expert shapes.

    The check uses safetensors headers only, so it is safe to run before model
    loading and does not require GPU memory.
    """

    path = Path(model_path)
    shapes = checkpoint_tensor_shapes(path)
    layers = int(config.num_hidden_layers)
    experts = int(config.num_experts)
    hidden = int(config.hidden_size)
    intermediate = int(config.moe_intermediate_size)
    expected: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (int(config.vocab_size), hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (int(config.vocab_size), hidden),
    }
    q_size = int(config.num_attention_heads) * int(config.head_dim)
    kv_size = int(config.num_key_value_heads) * int(config.head_dim)
    for layer in range(layers):
        prefix = f"model.layers.{layer}"
        expected.update(
            {
                f"{prefix}.input_layernorm.weight": (hidden,),
                f"{prefix}.post_attention_layernorm.weight": (hidden,),
                f"{prefix}.self_attn.q_norm.weight": (int(config.head_dim),),
                f"{prefix}.self_attn.k_norm.weight": (int(config.head_dim),),
                f"{prefix}.self_attn.q_proj.weight": (q_size, hidden),
                f"{prefix}.self_attn.k_proj.weight": (kv_size, hidden),
                f"{prefix}.self_attn.v_proj.weight": (kv_size, hidden),
                f"{prefix}.self_attn.o_proj.weight": (hidden, q_size),
                f"{prefix}.mlp.gate.weight": (experts, hidden),
            }
        )
        for expert in range(experts):
            expert_prefix = f"{prefix}.mlp.experts.{expert}"
            expected.update(
                {
                    f"{expert_prefix}.gate_proj.weight": (intermediate, hidden),
                    f"{expert_prefix}.up_proj.weight": (intermediate, hidden),
                    f"{expert_prefix}.down_proj.weight": (hidden, intermediate),
                }
            )
    missing = sorted(set(expected) - set(shapes))
    unexpected_shape = sorted(
        name for name, shape in expected.items() if name in shapes and shapes[name] != shape
    )
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} expected tensors: {missing[:3]}")
    if unexpected_shape:
        details = [(name, shapes[name], expected[name]) for name in unexpected_shape[:3]]
        raise ValueError(f"checkpoint tensor shapes do not match Qwen3-MoE config: {details}")
    coverage = validate_expert_tensor_names(
        tuple(shapes), num_hidden_layers=layers, num_experts=experts
    )
    expert_tensor_count = sum(len(entries) for entries in coverage.values())
    expected_expert_tensors = layers * experts * 3
    if expert_tensor_count != expected_expert_tensors:
        raise ValueError(
            f"expert tensor coverage is incomplete: {expert_tensor_count} / "
            f"{expected_expert_tensors}"
        )
    return CheckpointValidation(
        tensor_count=len(shapes),
        shard_count=len(tuple(path.glob("*.safetensors"))),
        expert_layers=len(coverage),
        expert_tensors=expert_tensor_count,
        expected_tensors=len(expected),
    )
