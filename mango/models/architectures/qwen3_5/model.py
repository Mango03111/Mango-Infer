"""Paged full attention and slot-based Gated DeltaNet for Qwen3.5 text."""

from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import nn

from mango.compute.layers.gated_delta import (
    causal_depthwise_conv,
    delta_prefill,
    gated_delta_update,
    triton_delta_ops,
)
from mango.compute.native_attention import fast_activation, fast_norm, paged_attention
from mango.kv import KVLayout
from mango.kv.recurrent_state import RecurrentLayout


class NativeQwen35(nn.Module):
    weight_shard = None
    pipeline_stage = None
    graph_batch_limit = 4

    def __init__(self, model, config, options):
        super().__init__()
        self.backbone = model.model
        self.head = model.lm_head
        self.weight_dtype = self.head.weight.dtype
        self.config = config.text_config
        self.attention_backend = options.attention_backend
        self.fast_ops = options.fast_ops
        self.full_layers = self.config.layer_types.count("full_attention")
        self.linear_layers = self.config.layer_types.count("linear_attention")
        device = self.head.weight.device
        self.delta_ops = (
            triton_delta_ops()
            if device.type == "cuda" and self.weight_dtype in (torch.float16, torch.bfloat16)
            and torch.cuda.get_device_capability(device) >= (8, 0) else None
        )
        # Text positions are identical on all three mRoPE axes. Precompute once.
        inv = self.backbone.rotary_emb.inv_freq.float()
        angle = torch.arange(options.context_length, device=device).float()[:, None] * inv
        angle = torch.cat((angle, angle), dim=-1)
        self.register_buffer("cos", angle.cos().to(self.weight_dtype), persistent=False)
        self.register_buffer("sin", angle.sin().to(self.weight_dtype), persistent=False)
        if self.fast_ops:
            for layer in self.backbone.layers:
                self._join_projections(layer.mlp, "gate_up_proj", ("gate_proj", "up_proj"))
                if layer.block_type == "linear_attention":
                    self._join_projections(
                        layer.linear_attn, "input_proj",
                        ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"),
                    )
                else:
                    self._join_projections(layer.self_attn, "qkv_proj", ("q_proj", "k_proj", "v_proj"))
            for norm in (self.backbone.norm, *(
                norm for layer in self.backbone.layers
                for norm in (layer.input_layernorm, layer.post_attention_layernorm)
            )):
                norm.register_buffer("inference_weight", (1 + norm.weight.float()).to(self.weight_dtype),
                                     persistent=False)

    @staticmethod
    def _join_projections(module, name, parts):
        projections = [getattr(module, part) for part in parts]
        joined = nn.Linear(projections[0].in_features, sum(p.out_features for p in projections),
                           bias=projections[0].bias is not None, device="meta")
        joined.weight = nn.Parameter(torch.cat([p.weight for p in projections]), requires_grad=False)
        if projections[0].bias is not None:
            joined.bias = nn.Parameter(torch.cat([p.bias for p in projections]), requires_grad=False)
        setattr(module, name, joined)
        for part in parts:
            delattr(module, part)

    def cache_layout(self, block_size):
        return KVLayout(
            self.full_layers, self.config.num_key_value_heads, self.config.head_dim,
            block_size, str(self.weight_dtype).removeprefix("torch."),
        )

    def recurrent_layout(self):
        cfg = self.config
        return RecurrentLayout(
            self.linear_layers,
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim,
            cfg.linear_conv_kernel_dim - 1, cfg.linear_num_value_heads,
            cfg.linear_key_head_dim, cfg.linear_value_head_dim,
        )

    def bind_cache(self, pool):
        self.pool = pool

    def bind_recurrent_state(self, pool):
        self.state = pool

    def compile_prefill(self):
        if self.delta_ops is None:
            raise ValueError("Qwen3.5 compiled Prefill requires FLA on CUDA with BF16 or FP16")
        # These pools have a fixed layout and must not share symbolic dimensions
        # with coincidentally equal input lengths (e.g. 128 tokens and head size 128).
        for cache in (self.state.conv, self.state.recurrent,
                      self.pool.key_cache, self.pool.value_cache):
            torch._dynamo.mark_static(cache)
        compiled = torch.compile(
            self._prefill, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False},
        )

        def forward(ids, positions, slots, tables, lengths, cu_query, prefill, max_query, max_key,
                    *, state_slots, counts):
            cpu_slots = torch.tensor(state_slots, dtype=torch.long)
            cu_cpu = torch.tensor((0, *accumulate(counts)), dtype=torch.long)
            return compiled(ids, positions, slots, tables, lengths, cu_query, max_query, max_key,
                            cpu_slots, cu_cpu)

        return forward

    def _prefill(self, ids, positions, slots, tables, lengths, cu_query, max_query, max_key,
                 cpu_slots, cu_cpu):
        return self._forward(
            ids, positions, (slots, tables, lengths, cu_query, True, max_query, max_key),
            cpu_slots, False, (), cu_cpu, cu_query.long(), compiled=True,
        )

    def forward_decode(self, ids, positions, slots, tables, lengths, cu_query, state_slots, max_key):
        return self._forward(
            ids, positions, (slots, tables, lengths, cu_query, False, 1, max_key),
            state_slots, True, (), None, None,
        )

    def logits(self, hidden):
        return self.head(hidden)

    def _rotate(self, tensor, cos, sin):
        part, tail = tensor.split((cos.shape[-1], tensor.shape[-1] - cos.shape[-1]), dim=-1)
        first, second = part.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return torch.cat((part * cos + rotated * sin, tail), dim=-1)

    def _full(self, layer, h, cos, sin, index, paged_args):
        dim = layer.head_dim
        if self.fast_ops:
            query_width = self.config.num_attention_heads * dim * 2
            kv_width = self.config.num_key_value_heads * dim
            query, k, v = layer.qkv_proj(h).split((query_width, kv_width, kv_width), dim=-1)
        else:
            query, k, v = layer.q_proj(h), layer.k_proj(h), layer.v_proj(h)
        q, gate = query.reshape(h.shape[0], -1, dim * 2).chunk(2, dim=-1)
        k = k.reshape(h.shape[0], -1, dim)
        v = v.reshape_as(k)
        q = self._rotate(layer.q_norm(q), cos, sin)
        k = self._rotate(layer.k_norm(k), cos, sin)
        out = paged_attention(
            q, k, v, self.pool.key_cache, self.pool.value_cache,
            *paged_args, self.attention_backend, index,
        )
        return layer.o_proj(out.flatten(1) * gate.flatten(1).sigmoid())

    def _linear(self, layer, h, index, slot_index, single_step, counts, cu_cpu, cu_gpu, compiled):
        if self.fast_ops:
            h_qkv, z, b, a = layer.input_proj(h).split(
                (layer.conv_dim, layer.value_dim, layer.num_v_heads, layer.num_v_heads), dim=-1,
            )
        else:
            h_qkv, z = layer.in_proj_qkv(h), layer.in_proj_z(h)
            b, a = layer.in_proj_b(h), layer.in_proj_a(h)
        if compiled:
            output = delta_prefill(
                h_qkv, b, a, layer.A_log, layer.dt_bias, layer.conv1d.weight,
                self.state.conv, self.state.recurrent, slot_index, cu_cpu, cu_gpu, index,
            )
        else:
            mix = causal_depthwise_conv(
                h_qkv, self.state.conv[index], layer.conv1d.weight, slot_index, single_step, counts,
            )
            q, k, v = mix.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
            q = q.reshape(-1, layer.num_k_heads, layer.head_k_dim)
            k = k.reshape_as(q)
            v = v.reshape(-1, layer.num_v_heads, layer.head_v_dim)
            pool = self.state.recurrent[index]
            output, final = gated_delta_update(
                q, k, v, -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias),
                b.sigmoid(), pool[slot_index], self.delta_ops, single_step, counts, cu_cpu, cu_gpu,
            )
            pool[slot_index] = final
        output = layer.norm(output.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim))
        return layer.out_proj(output.view(-1, layer.value_dim))

    def forward_recurrent(
        self, ids, positions, slots, tables, lengths, cu_query, prefill, max_query, max_key,
        *, state_slots, counts,
    ):
        first_slot = state_slots[0]
        if state_slots == tuple(range(first_slot, first_slot + len(state_slots))):
            slot_index = slice(first_slot, first_slot + len(state_slots))
        else:
            slot_index = torch.tensor(state_slots, dtype=torch.long, device=ids.device)
        single_step = max_query == 1
        cu_cpu = cu_gpu = None
        if self.delta_ops is not None and not single_step:
            cu_cpu = torch.tensor((0, *accumulate(counts)), dtype=torch.long)
            cu_gpu = cu_query.long()
        return self._forward(
            ids, positions, (slots, tables, lengths, cu_query, prefill, max_query, max_key),
            slot_index, single_step, counts, cu_cpu, cu_gpu,
        )

    def _forward(self, ids, positions, paged_args, slot_index, single_step, counts, cu_cpu, cu_gpu,
                 *, compiled=False):
        h = self.backbone.embed_tokens(ids)
        cos, sin = self.cos[positions, None], self.sin[positions, None]
        full_index = linear_index = 0
        for layer in self.backbone.layers:
            normalized = self._norm(h, layer.input_layernorm)
            if layer.block_type == "full_attention":
                update = self._full(layer.self_attn, normalized, cos, sin, full_index, paged_args)
                full_index += 1
            else:
                update = self._linear(layer.linear_attn, normalized, linear_index,
                                      slot_index, single_step, counts, cu_cpu, cu_gpu, compiled)
                linear_index += 1
            h = h + update
            normalized = self._norm(h, layer.post_attention_layernorm)
            if self.fast_ops:
                update = layer.mlp.down_proj(fast_activation(layer.mlp.gate_up_proj(normalized)))
            else:
                update = layer.mlp(normalized)
            h = h + update
        return self._norm(h, self.backbone.norm)

    def _norm(self, h, norm):
        if self.fast_ops:
            return fast_norm(h, norm.inference_weight, norm.eps)
        return norm(h)
