"""Native execution and checkpoint policy shared by Qwen3 Dense and MoE."""

from __future__ import annotations

from importlib.util import find_spec

import torch

from mango.distributed.pp import PipelineStage
from mango.models.architectures.qwen3.model import NativeQwen3, validate_qwen3_config
from mango.models.architectures.qwen3.moe_checkpoint import validate_qwen3_moe_checkpoint
from mango.models.architectures.qwen3.shards import (
    can_load_qwen3_shard,
    load_qwen3_shard,
    validate_qwen3_sharding,
)
from mango.models.architectures.qwen3.tensor_parallel import apply_tensor_parallel
from mango.models.interfaces import ExecutionOptions


class Qwen3Adapter:
    def validate_config(self, config):
        validate_qwen3_config(config.hf_config)

    def validate_runtime(self, options):
        pass

    def validate_parallel(self, config, parallel):
        if can_load_qwen3_shard(config, parallel):
            validate_qwen3_sharding(config, parallel)

    def load_local_weights(self, config, state, device, dtype):
        if state is not None and can_load_qwen3_shard(config, state.config):
            return load_qwen3_shard(config, state, device, dtype)
        return None

    def validate_checkpoint(self, config):
        if config.is_moe:
            validate_qwen3_moe_checkpoint(config.model_path, config.hf_config)

    def apply_tensor_parallel(self, model, state):
        apply_tensor_parallel(model, state)
        model.eval()

    def resolve_decode_backend(self, config, device, *, backend, cuda_graph, distributed):
        if not config.is_moe:
            if backend == "triton":
                raise ValueError("Triton MoE Decode requires a Qwen3-MoE checkpoint")
            return "torch"
        if cuda_graph and backend == "torch":
            raise ValueError("MoE CUDA Graph requires the Triton MoE Decode backend")
        if backend == "torch" or (backend == "auto" and not cuda_graph):
            return "torch"
        if config.model_type != "qwen3_moe" or distributed:
            raise ValueError("Triton MoE Decode requires single-GPU Qwen3-MoE execution")
        if config.dtype == "float32":
            raise ValueError("Triton MoE Decode requires float16 or bfloat16")
        if (
            device.type != "cuda" or not torch.version.cuda or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device) < (8, 0)
        ):
            raise ValueError("Triton MoE Decode requires an NVIDIA CUDA GPU with SM 8.0 or newer")
        if find_spec("triton") is None:
            raise ValueError("Triton MoE Decode requires Triton to be installed")
        return "triton"

    def build_execution(self, model, config, state, options: ExecutionOptions):
        if options.moe_decode_backend == "triton" and next(model.parameters()).dtype not in (
            torch.float16, torch.bfloat16,
        ):
            raise ValueError("Triton MoE Decode requires float16 or bfloat16")
        pipeline_stage = None if state is None else PipelineStage.for_model(state, config.num_hidden_layers)
        native = NativeQwen3(
            model, None, backend=options.attention_backend, fast_ops=options.fast_ops,
            context_length=options.context_length, pipeline_stage=pipeline_stage,
            moe_decode_backend=options.moe_decode_backend,
            experimental_fp8=options.experimental_fp8,
        )
        native.fused_norm_rope = options.fast_ops and options.fused_norm_rope
        native.fused_add_norm = options.fast_ops and options.fused_add_norm
        return native


ADAPTER = Qwen3Adapter()
