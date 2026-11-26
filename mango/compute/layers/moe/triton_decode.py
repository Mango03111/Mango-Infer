"""GPU-only expert projections for small Qwen3-MoE Decode batches."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _routed_linear(
    HIDDEN, EXPERT_IDS, WEIGHTS, OUTPUT,
    INPUT_SIZE: tl.constexpr, OUTPUT_SIZE: tl.constexpr,
    EXPERT_STRIDE: tl.constexpr, OUTPUT_STRIDE: tl.constexpr, INPUT_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(EXPERT_IDS + route).to(tl.int64)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    # One live row per tile. The remaining rows allow a Tensor Core dot.
    m = tl.arange(0, 16)
    acc = tl.full((16, BLOCK_N), 0, tl.float32)
    for tile in range(tl.cdiv(INPUT_SIZE, BLOCK_K)):
        col = tile * BLOCK_K + k
        x = tl.load(
            HIDDEN + route * INPUT_SIZE + col[None, :] + tl.zeros((16, 1), tl.int32),
            (m[:, None] == 0) & (col[None, :] < INPUT_SIZE), 0,
        )
        w = tl.load(
            WEIGHTS + expert * EXPERT_STRIDE + n[None, :] * OUTPUT_STRIDE
            + col[:, None] * INPUT_STRIDE,
            (col[:, None] < INPUT_SIZE) & (n[None, :] < OUTPUT_SIZE), 0,
        )
        acc = tl.dot(x, w, acc)
    tl.store(
        OUTPUT + route * OUTPUT_SIZE + n[None, :] + tl.zeros((16, 1), tl.int32),
        acc, (m[:, None] == 0) & (n[None, :] < OUTPUT_SIZE),
    )


def _project(hidden: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    routes, input_size = hidden.shape
    output_size = weights.shape[1]
    output = hidden.new_empty((routes, output_size))
    _routed_linear[(routes, triton.cdiv(output_size, 64))](
        hidden, expert_ids, weights, output, input_size, output_size,
        weights.stride(0), weights.stride(1), weights.stride(2), 64, 64, num_warps=4,
    )
    return output


def decode_experts(hidden, expert_ids, gate_up_weight, down_weight):
    """Compute one row per route with IDs read directly from device memory.

    The inputs are contiguous tensors from the local dispatcher and checkpoint.
    Both launch grids depend only on shapes, and replay reads the current IDs.
    """
    gate, up = _project(hidden, expert_ids, gate_up_weight).chunk(2, dim=-1)
    return _project(F.silu(gate) * up, expert_ids, down_weight)
