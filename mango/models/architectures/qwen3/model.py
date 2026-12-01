"""Qwen3 forward adapter with fused projections and explicit paged KV access.

Checkpoint loading and the reference model remain owned by Transformers. This
adapter reuses its loaded parameters, but owns the inference attention and loop.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from mango.compute.layers.moe import (
    apply_swiglu_experts,
    combine_tokens,
    dispatch_tokens,
    route_experts,
)
from mango.compute.layers.moe.experts import local_swiglu_experts
from mango.compute.native_attention import fast_activation, fast_norm, paged_attention
from mango.distributed.communication import Communicator
from mango.distributed.pp import PipelineCommunicator
from mango.distributed.pp.stage import PipelineStage
from mango.kv import KVLayout
from mango.quantization import apply_linear, is_fp8_linear
from mango.quantization.fp8 import MergedFP8Projections

MOE_TRITON_DECODE_MAX_BATCH = 4


def validate_qwen3_config(cfg):
    if cfg.model_type not in {"qwen3", "qwen3_moe"} or getattr(
        cfg, "use_sliding_window", False
    ):
        raise ValueError("native execution supports Qwen3 and Qwen3-MoE with full attention")
    rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError("native execution currently supports default RoPE")
    if getattr(cfg, "hidden_act", "silu") != "silu":
        raise ValueError("native execution requires SiLU activation")


class NativeQwen3(nn.Module):
    def __init__(
        self, reference: nn.Module, pool, *, backend: str, fast_ops: bool, context_length: int,
        pipeline_stage: PipelineStage | None = None, moe_decode_backend: str = "torch",
        experimental_fp8: bool = False,
    ) -> None:
        super().__init__()
        cfg = reference.config
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        self.num_layers = cfg.num_hidden_layers
        self.backbone = reference.model
        self.head = reference.lm_head
        self.pool = pool
        self.backend = backend
        self.pipeline_stage = pipeline_stage
        self._pipeline = PipelineCommunicator(pipeline_stage.state) if pipeline_stage else None
        self.fast_ops = fast_ops
        self.experimental_fp8 = experimental_fp8
        self._decode_experts = None
        if moe_decode_backend == "triton":
            from mango.compute.layers.moe.triton_decode import decode_experts

            self._decode_experts = decode_experts
        self.fused_norm_rope = fast_ops
        self.fused_add_norm = fast_ops
        # Register optional custom ops before torch.compile traces forward.
        if fast_ops:
            from mango.compute.fused import add_norm, norm_rope

            self._add_norm = add_norm
            self._norm_rope = norm_rope
        self.hidden_size = cfg.hidden_size
        self.weight_shard = getattr(reference, "_mango_weight_shard", None)
        self.weight_dtype = next(reference.parameters()).dtype
        self._tensor_comm = (
            Communicator(self.weight_shard) if self.weight_shard and self.weight_shard.tp_size > 1
            else None
        )
        tp_size = self.weight_shard.tp_size if self.weight_shard is not None else 1
        self.q_heads = cfg.num_attention_heads // tp_size
        self.kv_heads = cfg.num_key_value_heads // tp_size
        self.vocab_start = (cfg.vocab_size // tp_size) * (
            self.weight_shard.tensor_rank if self.weight_shard is not None else 0
        )
        self.head_dim = cfg.head_dim
        self.q_size = self.q_heads * self.head_dim
        self.kv_size = self.kv_heads * self.head_dim
        self.qkv_weights = nn.ParameterList()
        self.qkv_biases = nn.ParameterList()
        self.qkv_fp8 = nn.ModuleList()
        self.gate_up_weights = nn.ParameterList()
        self.gate_up_fp8 = nn.ModuleList()
        self.moe_layers: list[object | None] = []
        def full_weight(module, *, dim: int) -> torch.Tensor:
            weight = module.weight
            communicator = getattr(module, "_communicator", None)
            if communicator is not None and getattr(module, "tensor_parallel_size", 1) > 1:
                weight = communicator.all_gather(weight, dim=dim)
            return weight

        def full_bias(module) -> torch.Tensor | None:
            bias = module.bias
            communicator = getattr(module, "_communicator", None)
            if bias is not None and communicator is not None and getattr(module, "tensor_parallel_size", 1) > 1:
                bias = communicator.all_gather(bias, dim=0)
            return bias

        if pipeline_stage is None or self.weight_shard is not None:
            layer_start, layer_stop = 0, len(self.backbone.layers)
        else:
            layer_start, layer_stop = pipeline_stage.first_layer, pipeline_stage.last_layer
        self.layer_start, self.layer_stop = layer_start, layer_stop
        self.graph_batch_limit = MOE_TRITON_DECODE_MAX_BATCH if cfg.model_type == "qwen3_moe" else None
        for layer in self.backbone.layers[layer_start:layer_stop]:
            attn = layer.self_attn
            projections = (attn.q_proj, attn.k_proj, attn.v_proj)
            quantized_qkv = tuple(is_fp8_linear(projection) for projection in projections)
            if any(quantized_qkv) and not all(quantized_qkv):
                raise ValueError("Qwen3 Q/K/V projections must use the same quantization backend")
            if all(quantized_qkv):
                self.qkv_fp8.append(MergedFP8Projections(*projections))
                self.qkv_weights.append(None)
                self.qkv_biases.append(None)
            else:
                self.qkv_fp8.append(None)
                self.qkv_weights.append(
                    nn.Parameter(
                        torch.cat([full_weight(projection, dim=0) for projection in projections]),
                        requires_grad=False,
                    )
                )
                biases = [full_bias(projection) for projection in projections]
                bias = None
                if any(b is not None for b in biases):
                    bias = nn.Parameter(torch.cat(biases), requires_grad=False)
                self.qkv_biases.append(bias)
            if hasattr(layer.mlp, "experts") and hasattr(layer.mlp, "gate"):
                self.moe_layers.append(layer.mlp)
                self.gate_up_fp8.append(None)
                self.gate_up_weights.append(None)
            else:
                self.moe_layers.append(None)
                mlp = layer.mlp
                quantized_gate_up = (is_fp8_linear(mlp.gate_proj), is_fp8_linear(mlp.up_proj))
                if any(quantized_gate_up) and not all(quantized_gate_up):
                    raise ValueError("Qwen3 gate/up projections must use the same quantization backend")
                if all(quantized_gate_up):
                    self.gate_up_fp8.append(MergedFP8Projections(mlp.gate_proj, mlp.up_proj))
                    self.gate_up_weights.append(None)
                else:
                    self.gate_up_fp8.append(None)
                    self.gate_up_weights.append(
                        nn.Parameter(
                            torch.cat([
                                full_weight(mlp.gate_proj, dim=0),
                                full_weight(mlp.up_proj, dim=0),
                            ]),
                            requires_grad=False,
                        )
                    )
        device = reference.device
        theta = rope.get("rope_theta", getattr(cfg, "rope_theta", 1_000_000.0))
        frequencies = theta ** (
            -torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim
        )
        angles = torch.outer(torch.arange(context_length, device=device).float(), frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.eval()

    def cache_layout(self, block_size: int) -> KVLayout:
        num_layers = self.layer_stop - self.layer_start if self.weight_shard is not None else self.num_layers
        return KVLayout(
            num_layers, self.kv_heads, self.head_dim, block_size,
            str(self.weight_dtype).removeprefix("torch."),
        )

    def bind_cache(self, pool):
        self.pool = pool

    def compile_prefill(self):
        stage = self.pipeline_stage
        pipeline_parallel = stage is not None and stage.state.pp_size > 1
        compiled = torch.compile(
            self.forward_stage if pipeline_parallel else self,
            dynamic=True, fullgraph=True, options={"triton.cudagraphs": False},
        )
        return partial(self, stage_forward=compiled) if pipeline_parallel else compiled

    def norm(self, x, module):
        if self.fast_ops:
            return fast_norm(x, module.weight, module.variance_epsilon)
        return module(x)

    def rotate(self, x, cosine, sine):
        low, high = x.chunk(2, dim=-1)
        return torch.cat((low * cosine - high * sine, high * cosine + low * sine), dim=-1)

    def forward(
        self,
        ids,
        positions,
        slots,
        tables,
        lengths,
        cu_query,
        prefill: bool,
        max_query: int,
        max_key: int,
        *,
        stage_forward=None,
    ):
        stage = self.pipeline_stage
        hidden = None
        if stage is not None and not stage.is_first:
            hidden = torch.empty(
                (ids.shape[0], self.hidden_size),
                dtype=self.weight_dtype,
                device=ids.device,
            )
            self._pipeline.recv_forward(hidden)
        # Prefill can compile the local stage separately from P2P and broadcast.
        local_forward = self.forward_stage if stage_forward is None else stage_forward
        hidden = local_forward(
            ids, hidden, positions, slots, tables, lengths, cu_query, prefill, max_query, max_key
        )
        if stage is not None and stage.state.pp_size > 1:
            self._pipeline.send_forward(hidden)
            if self.weight_shard is None:
                self._pipeline.recv_backward(hidden)
                self._pipeline.send_backward(hidden)
                source = stage.state.rank - stage.state.pipeline_rank * stage.state.tp_size
                Communicator(stage.state).broadcast(hidden, src=source, group=stage.state.pipeline_group)
        return hidden

    def forward_stage(
        self,
        ids,
        hidden,
        positions,
        slots,
        tables,
        lengths,
        cu_query,
        prefill: bool,
        max_query: int,
        max_key: int,
    ):
        if hidden is None:
            if self._tensor_comm is None:
                h = self.backbone.embed_tokens(ids)
            else:
                local_ids = ids - self.vocab_start
                owned = (local_ids >= 0) & (local_ids < self.backbone.embed_tokens.num_embeddings)
                h = self.backbone.embed_tokens(local_ids.masked_fill(~owned, 0))
                h = self._tensor_comm.all_reduce(h.masked_fill(~owned[:, None], 0))
        else:
            h = hidden
        cosine = self.cos[positions].to(h.dtype)[:, None] if not self.fused_norm_rope else None
        sine = self.sin[positions].to(h.dtype)[:, None] if not self.fused_norm_rope else None
        residual = None
        for i, layer in enumerate(self.backbone.layers[self.layer_start:self.layer_stop]):
            if residual is None:
                residual = h
                h = self.norm(h, layer.input_layernorm)
            elif self.fused_add_norm:
                h, residual = self._add_norm(
                    h,
                    residual,
                    layer.input_layernorm.weight,
                    layer.input_layernorm.variance_epsilon,
                )
            else:
                residual = h
                h = self.norm(h, layer.input_layernorm)
            qkv_fp8 = self.qkv_fp8[i]
            if qkv_fp8 is None:
                q, k, v = F.linear(h, self.qkv_weights[i], self.qkv_biases[i]).split(
                    (self.q_size, self.kv_size, self.kv_size), dim=-1
                )
            else:
                q, k, v = qkv_fp8(h, optimized=self.experimental_fp8)
            q = q.reshape(-1, self.q_heads, self.head_dim)
            k = k.reshape(-1, self.kv_heads, self.head_dim)
            if self.fused_norm_rope:
                q, k = self._norm_rope(
                    q,
                    k,
                    layer.self_attn.q_norm.weight,
                    layer.self_attn.k_norm.weight,
                    self.cos,
                    self.sin,
                    positions,
                    layer.self_attn.q_norm.variance_epsilon,
                    layer.self_attn.k_norm.variance_epsilon,
                )
            else:
                q = self.norm(q, layer.self_attn.q_norm)
                k = self.norm(k, layer.self_attn.k_norm)
                q = self.rotate(q, cosine, sine)
                k = self.rotate(k, cosine, sine)
            v = v.reshape(-1, self.kv_heads, self.head_dim)
            attended = paged_attention(
                q,
                k,
                v,
                self.pool.key_cache,
                self.pool.value_cache,
                slots,
                tables,
                lengths,
                cu_query,
                prefill,
                max_query,
                max_key,
                self.backend,
                i,
            )
            h = self._output_projection(layer.self_attn.o_proj, attended.flatten(1))
            gate_up_fp8 = self.gate_up_fp8[i]
            gate_up = None
            if self.experimental_fp8 and gate_up_fp8 is not None:
                gate_up, residual = gate_up_fp8.after_add_norm(
                    h, residual, layer.post_attention_layernorm,
                )
            elif self.fused_add_norm:
                h, residual = self._add_norm(
                    h,
                    residual,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.variance_epsilon,
                )
            else:
                residual = residual + h
                h = self.norm(residual, layer.post_attention_layernorm)
            moe = self.moe_layers[i]
            if moe is not None:
                routing = route_experts(
                    apply_linear(moe.gate, h)
                    if is_fp8_linear(moe.gate)
                    else F.linear(h, moe.gate.weight),
                    int(moe.gate.top_k),
                    renormalize=bool(moe.gate.norm_topk_prob),
                )
                packed, plan = dispatch_tokens(h, routing.expert_ids, routing.weights)
                up, down = moe.experts.gate_up_proj, moe.experts.down_proj
                if (
                    not prefill and self._decode_experts is not None
                    and h.shape[0] <= MOE_TRITON_DECODE_MAX_BATCH
                ):
                    expert_output = self._decode_experts(packed, plan.expert_ids, up, down)
                else:
                    experts = (
                        local_swiglu_experts if torch.compiler.is_compiling()
                        else apply_swiglu_experts
                    )
                    expert_output = experts(
                        packed, plan.expert_ids, up, down, int(moe.experts.num_experts)
                    )
                h = combine_tokens(expert_output, plan)
            else:
                if gate_up_fp8 is None:
                    projected = F.linear(h, self.gate_up_weights[i])
                    gate, up = projected.chunk(2, dim=-1)
                elif gate_up is not None:
                    gate, up = gate_up
                else:
                    gate, up = gate_up_fp8(h)
                if self.fast_ops and gate_up_fp8 is None:
                    activated = fast_activation(projected)
                else:
                    activated = F.silu(gate) * up
                h = self._output_projection(layer.mlp.down_proj, activated)
            if not self.fused_add_norm:
                h = residual + h
        stage = self.pipeline_stage
        if stage is None or stage.is_last:
            if self.fused_add_norm and residual is not None:
                h = self._add_norm(
                    h, residual, self.backbone.norm.weight, self.backbone.norm.variance_epsilon
                )[0]
            else:
                h = self.norm(h, self.backbone.norm)
        elif self.fused_add_norm and residual is not None:
            # The next stage starts with a single hidden tensor. Merge both
            # branches here so it receives the full output of this layer.
            h = residual + h
        return h

    def _output_projection(self, projection, hidden):
        if self._tensor_comm is None:
            return apply_linear(projection, hidden, optimized=self.experimental_fp8)
        partial = F.linear(hidden, projection.weight)
        output = self._tensor_comm.all_reduce(partial)
        return output if projection.bias is None else output + projection.bias

    def logits(self, hidden):
        if self.head is None:
            return None
        output = apply_linear(self.head, hidden)
        return output if self._tensor_comm is None else self._tensor_comm.all_gather(output)
