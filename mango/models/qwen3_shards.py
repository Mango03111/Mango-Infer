"""Load the dense Qwen3 checkpoint tensors owned by one model rank."""

from __future__ import annotations

from collections import defaultdict

import torch
from safetensors import safe_open
from torch import nn
from transformers import GenerationConfig, Qwen3ForCausalLM

from mango.distributed.config import DistributedConfig
from mango.distributed.process_group import ParallelState
from mango.distributed.topology import ParallelTopology
from mango.models.config import ModelConfig

_COLUMN = {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "embed_tokens", "lm_head"}
_ROW = {"o_proj", "down_proj"}


def can_load_qwen3_shard(config: ModelConfig, parallel: DistributedConfig) -> bool:
    return (
        config.model_type == "qwen3"
        and (parallel.tensor_parallel_size > 1 or parallel.pipeline_parallel_size > 1)
        and any(config.model_path.glob("*.safetensors"))
    )


def validate_qwen3_sharding(config: ModelConfig, parallel: DistributedConfig) -> None:
    if parallel.pipeline_parallel_size > config.num_hidden_layers:
        raise ValueError("pipeline_parallel_size cannot exceed the number of model layers")
    tp = parallel.tensor_parallel_size
    for name in ("num_attention_heads", "num_key_value_heads", "intermediate_size", "vocab_size"):
        if getattr(config.hf_config, name) % tp:
            raise ValueError(f"{name} must be divisible by tensor_parallel_size={tp}")


def _source_name(local_name: str, first_layer: int) -> str:
    if local_name.startswith("model.layers."):
        _, _, layer, suffix = local_name.split(".", 3)
        return f"model.layers.{first_layer + int(layer)}.{suffix}"
    return local_name


def _read_parameter(handle, name, local_name, shape, state):
    window = handle.get_slice(name)
    if tuple(window.get_shape()) != tuple(shape):
        raise ValueError(f"checkpoint shape mismatch for {name}: {window.get_shape()} != {tuple(shape)}")
    projection, parameter = local_name.split(".")[-2:]
    if state.tp_size > 1:
        if projection in _COLUMN:
            width = shape[0] // state.tp_size
            start = state.tensor_rank * width
            return window[start:start + width]
        if projection in _ROW and parameter == "weight":
            width = shape[1] // state.tp_size
            start = state.tensor_rank * width
            return window[:, start:start + width]
    return handle.get_tensor(name)


def load_qwen3_shard(config: ModelConfig, state: ParallelState, device, dtype) -> nn.Module:
    validate_qwen3_sharding(config, state.config)
    cfg = config.hf_config
    first, end = ParallelTopology(state.config).stage_layers(config.num_hidden_layers)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    model.model.layers = model.model.layers[first:end]
    if state.pipeline_rank != 0:
        model.model.embed_tokens = None
    if state.pipeline_rank != state.pp_size - 1:
        model.model.norm = None
        model.lm_head = None

    # Headers can be read for the whole checkpoint. Materialize only the local
    # layers and the needed TP slices of linear and vocabulary weights.
    by_name = {}
    for path in sorted(config.model_path.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118
                if name in by_name:
                    raise ValueError(f"duplicate checkpoint parameter: {name}")
                by_name[name] = path
    operations = defaultdict(list)
    tied = cfg.tie_word_embeddings
    aliases = ("model.embed_tokens.weight", "lm_head.weight")
    tied_source = next((name for name in aliases if name in by_name), None)
    for local_name, parameter in model.named_parameters(remove_duplicate=False):
        source_name = _source_name(local_name, first)
        if tied and local_name in aliases:
            if local_name == "lm_head.weight" and model.model.embed_tokens is not None:
                continue
            source_name = tied_source or source_name
        path = by_name.get(source_name)
        if path is None:
            raise ValueError(f"checkpoint is missing required parameter: {source_name}")
        operations[path].append((local_name, source_name, parameter.shape))
    for path, parameters in operations.items():
        with safe_open(path, framework="pt", device="cpu") as handle:
            for local_name, source_name, shape in parameters:
                value = _read_parameter(handle, source_name, local_name, shape, state)
                parent, name = local_name.rsplit(".", 1)
                module = model.get_submodule(parent)
                weight = nn.Parameter(value.to(device=device, dtype=dtype), requires_grad=False)
                setattr(module, name, weight)
                if name == "weight" and isinstance(module, nn.Linear):
                    module.out_features, module.in_features = weight.shape
                elif name == "weight" and isinstance(module, nn.Embedding):
                    module.num_embeddings = weight.shape[0]
    if tied and model.model.embed_tokens is not None and model.lm_head is not None:
        model.lm_head.weight = model.model.embed_tokens.weight
        model.lm_head.out_features = model.lm_head.weight.shape[0]
    if (config.model_path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(config.model_path)
    model._mango_weight_shard = state
    return model.eval()
