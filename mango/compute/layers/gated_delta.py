"""Gated DeltaNet prefill and decode with an optional Triton backend."""

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=1)
def triton_delta_ops():
    try:
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )
    except ImportError:
        return None
    return chunk_gated_delta_rule, fused_recurrent_gated_delta_rule


def torch_delta_rule(q, k, v, g, beta, initial_state):
    """FP32 recurrence shared by the device fallback and CPU tests."""
    groups = v.shape[-2] // q.shape[-2]
    q = q.float().repeat_interleave(groups, dim=-2)
    k = k.float().repeat_interleave(groups, dim=-2)
    q = q * (q.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt() * q.shape[-1] ** -0.5
    k = k * (k.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
    state = initial_state
    output = []
    for step in range(v.shape[1]):
        query, key = q[:, step, :, :, None], k[:, step, :, :, None]
        state = state * g[:, step, :, None, None].exp()
        delta = (v[:, step].float() - (state * key).sum(dim=-2)) * beta[:, step, :, None]
        state = state + key * delta.unsqueeze(-2)
        output.append((state * query).sum(dim=-2))
    return torch.stack(output, dim=1).to(v.dtype), state


def causal_depthwise_conv(projected, history, weight, slots, single_step, counts):
    recent = history[slots]
    if single_step:
        window = torch.cat((recent, projected[:, None]), dim=1)
        history[slots] = window[:, 1:]
        convolved = (window.float() * weight[:, 0].T.float()).sum(dim=1).to(projected.dtype)
        return F.silu(convolved)
    outputs = []
    for row, segment in enumerate(projected.split(counts)):
        window = torch.cat((recent[row], segment))
        outputs.append(F.conv1d(window.T[None], weight, groups=projected.shape[-1])[0].T)
        recent[row].copy_(window[-recent.shape[1]:])
    if not isinstance(slots, slice):
        history[slots] = recent
    return F.silu(torch.cat(outputs))


def gated_delta_update(q, k, v, g, beta, initial, ops, single_step, counts, cu_cpu, cu_gpu):
    if single_step:
        args = tuple(t[:, None] for t in (q, k, v, g, beta))
        if ops is None:
            return torch_delta_rule(*args, initial)
        return ops[1](
            *args[:3], g=args[3], beta=args[4], initial_state=initial,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    if ops is not None:
        return ops[0](
            q[None], k[None], v[None], g=g[None], beta=beta[None],
            initial_state=initial, output_final_state=True, use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_gpu, cu_seqlens_cpu=cu_cpu,
        )
    mixed = [t.split(counts) for t in (q, k, v, g, beta)]
    result = [
        torch_delta_rule(*(t[None] for t in parts), initial[row:row + 1])
        for row, parts in enumerate(zip(*mixed, strict=True))
    ]
    return (torch.cat([value for value, _ in result], dim=1),
            torch.cat([state for _, state in result]))


@torch.library.custom_op("mango::delta_prefill", mutates_args=("history", "state"))
def delta_prefill(
    projected: torch.Tensor, b: torch.Tensor, a: torch.Tensor, log_a: torch.Tensor,
    dt_bias: torch.Tensor, weight: torch.Tensor, history: torch.Tensor, state: torch.Tensor,
    cpu_slots: torch.Tensor, cu_cpu: torch.Tensor, cu_gpu: torch.Tensor, layer: int,
) -> torch.Tensor:
    # Keeping variable-length kernel dispatch outside Dynamo avoids recompiling
    # when the composition of a continuous batch changes.
    counts = (cu_cpu[1:] - cu_cpu[:-1]).tolist()
    single_step = max(counts) == 1
    owners = cpu_slots.tolist()
    start = owners[0]
    if owners == list(range(start, start + len(owners))):
        slots = slice(start, start + len(owners))
    else:
        slots = cpu_slots.to(projected.device)
    pool = state[layer]
    initial = pool[slots]
    mix = causal_depthwise_conv(projected, history[layer], weight, slots, single_step, counts)
    value_heads, key_dim, value_dim = initial.shape[-3:]
    value_width = value_heads * value_dim
    key_width = (mix.shape[-1] - value_width) // 2
    q, k, v = mix.split((key_width, key_width, value_width), dim=-1)
    q = q.reshape(mix.shape[0], -1, key_dim)
    k = k.reshape_as(q)
    v = v.reshape(mix.shape[0], value_heads, value_dim)
    output, final = gated_delta_update(
        q, k, v, -log_a.float().exp() * F.softplus(a.float() + dt_bias), b.sigmoid(),
        initial, triton_delta_ops(), single_step, counts, cu_cpu, cu_gpu,
    )
    pool[slots] = final
    return output.reshape(mix.shape[0], value_width)


@delta_prefill.register_fake
def _delta_prefill_fake(projected, b, a, log_a, dt_bias, weight, history, state,
                        cpu_slots, cu_cpu, cu_gpu, layer):
    return projected.new_empty((projected.shape[0], state.shape[-3] * state.shape[-1]))
