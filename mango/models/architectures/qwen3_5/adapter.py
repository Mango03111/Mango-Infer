"""Deployment checks and text-only checkpoint loading for Qwen3.5."""

from collections import defaultdict

import torch
from torch import nn
from transformers import GenerationConfig

from mango.models.loaders.safetensors import checkpoint_tensor_files, open_shard, read_tensor


class Qwen35Adapter:
    def validate_config(self, config):
        from transformers.models.qwen3_5 import Qwen3_5ForCausalLM  # noqa: F401

        text = config.text_config
        layers = text.layer_types
        if (
            len(layers) != text.num_hidden_layers
            or set(layers) != {"full_attention", "linear_attention"}
            or text.hidden_act != "silu"
            or config.is_moe
            or text.rope_parameters.get("rope_type", "default") != "default"
        ):
            raise ValueError("Qwen3.5 native execution requires dense hybrid layers and default RoPE")

    def validate_runtime(self, options):
        if options.prefix_backend != "none" or options.kv_policy != "reserved":
            raise ValueError("Qwen3.5 requires prefix_backend=none and kv_policy=reserved")
        if options.async_decode:
            raise ValueError("Qwen3.5 requires synchronous decode")

    def resolve_decode_backend(self, config, device, *, backend, cuda_graph, distributed):
        if distributed:
            raise ValueError("Qwen3.5 requires single-device execution")
        if backend == "triton":
            raise ValueError("the MoE Decode backend is unavailable for dense Qwen3.5")
        return "torch"

    def validate_parallel(self, config, parallel):
        if parallel.is_distributed:
            raise ValueError("Qwen3.5 requires single-device execution")

    def validate_checkpoint(self, config):
        # The native loader validates selected tensors as it builds the text decoder.
        pass

    def apply_tensor_parallel(self, model, state):
        raise ValueError("Qwen3.5 requires single-device execution")

    def load_local_weights(self, config, state, device, dtype):
        from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

        text = config.text_config
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text)
        by_name = checkpoint_tensor_files(config.model_path)
        wrapper = config.model_type == "qwen3_5"
        by_shard = defaultdict(list)
        for name, parameter in model.named_parameters(remove_duplicate=False):
            if name == "lm_head.weight" and text.tie_word_embeddings:
                continue
            source = name
            if wrapper and name.startswith("model."):
                source = "model.language_model." + name.removeprefix("model.")
            if source not in by_name:
                raise ValueError(f"checkpoint is missing required Qwen3.5 parameter: {source}")
            by_shard[by_name[source]].append((name, source, parameter.shape))
        for shard, entries in by_shard.items():
            with open_shard(shard) as handle:
                for name, source, shape in entries:
                    value = read_tensor(handle, source, shape).to(device=device, dtype=dtype)
                    parent, attr = name.rsplit(".", 1)
                    setattr(model.get_submodule(parent), attr, nn.Parameter(value, requires_grad=False))
        if text.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(text).to(device)
        if (config.model_path / "generation_config.json").is_file():
            model.generation_config = GenerationConfig.from_pretrained(config.model_path)
        return model.eval()

    def build_execution(self, model, config, state, options):
        from mango.models.architectures.qwen3_5.model import NativeQwen35

        return NativeQwen35(model, config, options)


ADAPTER = Qwen35Adapter()
