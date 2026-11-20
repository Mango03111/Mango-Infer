"""Qwen3 forward adapter with fused projections and explicit paged KV access.

Checkpoint loading and the reference model remain owned by Transformers. This
adapter reuses its loaded parameters, but owns the inference attention and loop.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mango.compute.layers.moe import (
    apply_swiglu_experts,
    combine_tokens,
    dispatch_tokens,
    route_experts,
)
from mango.compute.native_attention import fast_activation, fast_norm, paged_attention
from mango.distributed.communication import Communicator
from mango.distributed.pp import PipelineCommunicator
from mango.distributed.pp.stage import PipelineStage


class NativeQwen3(nn.Module):
    def __init__(
        self, reference: nn.Module, pool, *, backend: str, fast_ops: bool, context_length: int,
        pipeline_stage: PipelineStage | None = None,
    ) -> None:
        super().__init__()
        cfg = reference.config
        if cfg.model_type not in {"qwen3", "qwen3_moe"} or getattr(
            cfg, "use_sliding_window", False
        ):
            raise ValueError("native execution supports Qwen3 and Qwen3-MoE with full attention")
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("native execution currently supports default RoPE")
        if getattr(cfg, "hidden_act", "silu") != "silu":
            raise ValueError("native execution requires SiLU activation")
        self.backbone = reference.model
        self.head = reference.lm_head
        self.pool = pool
        self.backend = backend
        self.pipeline_stage = pipeline_stage
        self._pipeline = PipelineCommunicator(pipeline_stage.state) if pipeline_stage else None
        self.fast_ops = fast_ops
        self.fused_norm_rope = fast_ops
        self.fused_add_norm = fast_ops
        # Register optional custom ops before torch.compile traces forward.
        if fast_ops:
            from mango.compute.fused import add_norm, norm_rope

            self._add_norm = add_norm
            self._norm_rope = norm_rope
        self.hidden_size = cfg.hidden_size
        self.q_heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_size = self.q_heads * self.head_dim
        self.kv_size = self.kv_heads * self.head_dim
        self.qkv_weights = nn.ParameterList()
        self.qkv_biases = nn.ParameterList()
        self._parallel_state = getattr(reference, "_mango_parallel_state", None)
        self.gate_up_weights = nn.ParameterList()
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

        if pipeline_stage is None:
            layer_start, layer_stop = 0, len(self.backbone.layers)
        else:
            layer_start, layer_stop = pipeline_stage.first_layer, pipeline_stage.last_layer
        for layer in self.backbone.layers[layer_start:layer_stop]:
            attn = layer.self_attn
            self.qkv_weights.append(
                nn.Parameter(
                    torch.cat([
                        full_weight(attn.q_proj, dim=0),
                        full_weight(attn.k_proj, dim=0),
                        full_weight(attn.v_proj, dim=0),
                    ]),
                    requires_grad=False,
                )
            )
            biases = [full_bias(attn.q_proj), full_bias(attn.k_proj), full_bias(attn.v_proj)]
            if any(b is not None for b in biases):
                self.qkv_biases.append(nn.Parameter(torch.cat(biases), requires_grad=False))
            if hasattr(layer.mlp, "experts") and hasattr(layer.mlp, "gate"):
                self.moe_layers.append(layer.mlp)
            else:
                self.moe_layers.append(None)
                self.gate_up_weights.append(
                    nn.Parameter(
                        torch.cat([
                            full_weight(layer.mlp.gate_proj, dim=0),
                            full_weight(layer.mlp.up_proj, dim=0),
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
    ):
        if self.pipeline_stage is not None and not self.pipeline_stage.is_first:
            h = torch.empty(
                (ids.shape[0], self.hidden_size),
                dtype=self.backbone.embed_tokens.weight.dtype,
                device=ids.device,
            )
            self._pipeline.recv_forward(h)
        else:
            h = self.backbone.embed_tokens(ids)
        cosine = self.cos[positions].to(h.dtype)[:, None] if not self.fused_norm_rope else None
        sine = self.sin[positions].to(h.dtype)[:, None] if not self.fused_norm_rope else None
        residual = None
        layer_start = self.pipeline_stage.first_layer if self.pipeline_stage else 0
        layer_stop = self.pipeline_stage.last_layer if self.pipeline_stage else len(self.backbone.layers)
        for i, layer in enumerate(self.backbone.layers[layer_start:layer_stop]):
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
            bias = self.qkv_biases[i] if len(self.qkv_biases) else None
            q, k, v = F.linear(h, self.qkv_weights[i], bias).split(
                (self.q_size, self.kv_size, self.kv_size), dim=-1
            )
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
            h = layer.self_attn.o_proj(attended.flatten(1))
            if self.fused_add_norm:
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
                    F.linear(h, moe.gate.weight),
                    int(moe.gate.top_k),
                    renormalize=bool(moe.gate.norm_topk_prob),
                )
                packed, plan = dispatch_tokens(h, routing.expert_ids, routing.weights)
                expert_output = apply_swiglu_experts(
                    packed,
                    plan.expert_ids,
                    moe.experts.gate_up_proj,
                    moe.experts.down_proj,
                    int(moe.experts.num_experts),
                )
                h = combine_tokens(expert_output, plan)
            else:
                projected = F.linear(h, self.gate_up_weights[i])
                if self.fast_ops:
                    activated = fast_activation(projected)
                else:
                    gate, up = projected.chunk(2, dim=-1)
                    activated = F.silu(gate) * up
                h = layer.mlp.down_proj(activated)
            if not self.fused_add_norm:
                h = residual + h
        if self.pipeline_stage is not None and self.pipeline_stage.state.pp_size > 1:
            self._pipeline.send_forward(h)
            self._pipeline.recv_backward(h)
            self._pipeline.send_backward(h)
            if self.pipeline_stage.is_first:
                h = self.norm(h, self.backbone.norm)
            source = self.pipeline_stage.state.rank - (self.pipeline_stage.state.pipeline_rank * self.pipeline_stage.state.tp_size)
            Communicator(self.pipeline_stage.state).broadcast(
                h, src=source, group=self.pipeline_stage.state.pipeline_group
            )
            return h
        if self.fused_add_norm:
            return self._add_norm(
                h, residual, self.backbone.norm.weight, self.backbone.norm.variance_epsilon
            )[0]
        return self.norm(h, self.backbone.norm)

    def logits(self, hidden):
        return self.head(hidden)
