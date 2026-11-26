"""Numerics and state invalidation for the optional GPU execution optimizations."""

import os
from dataclasses import replace

import pytest
import torch

from mango.compute.runtime import RuntimeConfig
from mango.engine import SingleGPUWorker
from tests.integration.test_engine_integration_gpu import engine_and_runner as _base_fixture

engine_and_runner = _base_fixture
pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1", reason="set MANGO_GPU_TESTS=1 on a free CUDA device"
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 4, 128])
def test_fused_norm_rope_and_residual_rounding(dtype, rows):
    from mango.compute.fused import add_norm, norm_rope
    from mango.compute.native_attention import fast_norm

    torch.manual_seed(17)
    dim, qh, kh = 128, 16, 8
    packed = torch.randn(rows, (qh + 2 * kh) * dim, device="cuda", dtype=dtype)
    q, k, _ = packed.split((qh * dim, kh * dim, kh * dim), -1)
    q, k = q.reshape(rows, qh, dim), k.reshape(rows, kh, dim)
    qw = torch.randn(dim, device="cuda", dtype=dtype)
    kw = torch.randn_like(qw)
    angles = torch.randn(512, dim // 2, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    positions = torch.arange(rows, device="cuda") + 7
    oq, ok = norm_rope(q, k, qw, kw, cos, sin, positions, 1e-6, 1e-5)

    def reference(x, w, eps):
        x = fast_norm(x, w, eps)
        low, high = x.chunk(2, -1)
        c, s = cos[positions].to(dtype)[:, None], sin[positions].to(dtype)[:, None]
        return torch.cat((low * c - high * s, high * c + low * s), -1)

    tolerance = 0.002 if dtype == torch.float16 else 0.02
    torch.testing.assert_close(oq, reference(q, qw, 1e-6), atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(ok, reference(k, kw, 1e-5), atol=tolerance, rtol=tolerance)
    x = torch.randn(rows, 1024, device="cuda", dtype=dtype)
    residual, weight = torch.randn_like(x), torch.randn(1024, device="cuda", dtype=dtype)
    out, summed = add_norm(x, residual, weight, 1e-6)
    torch.testing.assert_close(summed, x + residual, atol=0, rtol=0)
    torch.testing.assert_close(out, fast_norm(summed, weight, 1e-6), atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("page_size", [256, 512])
def test_device_metadata_updates_use_the_page_table_at_boundaries(page_size):
    from mango.compute.fused import advance_decode

    n = 3
    tables = torch.tensor([[4, 2], [5, 3], [6, 1]], device="cuda", dtype=torch.int32)
    positions = torch.tensor([page_size - 1, page_size - 2, 0], device="cuda")
    lengths = (positions + 1).to(torch.int32)
    slots = torch.zeros(n, device="cuda", dtype=torch.long)
    ids = torch.zeros_like(slots)
    cu = torch.arange(n + 1, dtype=torch.int32, device="cuda")
    tokens = torch.tensor([7, 8, 9], device="cuda")
    advance_decode((ids, positions, slots, tables, lengths, cu), tokens, page_size)
    assert positions.tolist() == [page_size, page_size - 1, 1]
    assert lengths.tolist() == [page_size + 1, page_size, 2]
    assert slots.tolist() == [2 * page_size, 5 * page_size + page_size - 1, 6 * page_size + 1]
    assert ids.tolist() == tokens.tolist()


@pytest.mark.parametrize("async_decode", [False, True])
def test_metadata_reuse_invalidates_on_membership_growth_and_retirement(
    engine_and_runner, async_decode
):
    _, runner, _ = engine_and_runner
    worker = SingleGPUWorker.from_runner(
        runner,
        RuntimeConfig(
            context_length=1024,
            num_blocks=16,
            max_batch_size=4,
            token_budget=1024,
            attention_backend="flash",
            fast_ops=True,
            cuda_graph=True,
            async_decode=async_decode,
            prefix_backend="hash",
        ),
    )
    runtime = worker.runtime
    runtime.eos = set()
    try:
        prompt = [(i * 17 + 11) % 32000 for i in range(254)]
        expected = runner.generate(torch.tensor([prompt], device=runner.device), max_new_tokens=9)
        one = runtime.add_request(prompt, max_new_tokens=9, ignore_eos=True)
        for _ in range(4):
            runtime.step()
        two = runtime.add_request(prompt, max_new_tokens=9, ignore_eos=True)
        runtime.run()
        assert tuple(one.generated_ids) == tuple(two.generated_ids) == expected
        assert runtime.stats["gpu_metadata_updates"] > 0
        assert runtime.stats["graph_metadata_direct_replays"] > 0
        assert runtime.stats["metadata_rebuilds"] > 2
        assert runtime._decode_metadata is None
        assert runtime._device_samples is None
        assert runtime.pool.available_blocks == 16
        # Reusing a retired ID after forgetting must not reuse the old token input.
        runtime.forget(one.request_id)
        again = runtime.add_request([11, 13, 17], max_new_tokens=4, request_id=one.request_id)
        runtime.run()
        # Isolate state reuse by comparing against a fresh runtime with the same operators.
        reference = SingleGPUWorker.from_runner(
            runner, replace(runtime.config, cuda_graph=False, async_decode=False)
        )
        try:
            fresh = reference.runtime.add_request([11, 13, 17], max_new_tokens=4)
            reference.runtime.run()
            assert again.generated_ids == fresh.generated_ids
        finally:
            reference.close()
    finally:
        worker.close()
    assert runtime.pool.manager.free_blocks == 16
