"""Real checkpoint validation for recurrent graph replay and compiled prefill."""

import os
from pathlib import Path

import pytest
import torch

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime


def _exercise(checkpoint, *, cuda_graph=False, compile_prefill=False):
    runner = ModelRunner.from_pretrained(checkpoint, device="cuda:0", rank_local=True)
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=512, num_blocks=16, max_batch_size=5, token_budget=128,
            attention_backend="flash", fast_ops=True,
            cuda_graph=cuda_graph, compile_prefill=compile_prefill,
        ),
    )
    trace = []

    def sample(logits, requests):
        assert logits.isfinite().all()
        trace.append((tuple(r.request_id for r in requests), logits.float().cpu()))
        # Feed identical histories even when BF16 rounding changes a greedy choice.
        return torch.tensor([33 + len(r.generated_ids) for r in requests], device=logits.device)

    runtime._sample = sample
    try:
        requests = [runtime.add_request([5 + i] * 11, max_new_tokens=12, ignore_eos=True)
                    for i in range(5)]
        runtime.step()  # Shared prefill.
        runtime.step()  # Batch 5 falls back to eager.
        runtime.cancel(requests[1].request_id)
        runtime.cancel(requests[3].request_id)
        runtime.step()  # Capture batch 3 with non-contiguous slots (0, 2, 4).
        page_crossing = runtime.add_request([1, 15, 29] * 85, max_new_tokens=7, ignore_eos=True)
        runtime.run()
        assert len(page_crossing.generated_ids) == 7  # Two chunks, then decode across position 256.
        reuse = runtime.add_request([10], max_new_tokens=4, ignore_eos=True)
        runtime.run()
        assert len(reuse.generated_ids) == 4
        assert runtime.pool.manager.free_blocks == 16
        assert runtime._recurrent.free_slots == 5
        assert runtime.stats["decode_tokens"] > 0
        if cuda_graph:
            assert {1, 3} <= runtime._graphs.keys()
            assert runtime.stats["graph_replays"] > 0
            assert runtime.stats["graph_eager_fallbacks"] > 0
        if compile_prefill:
            assert runtime.stats["compiled_prefills"] >= 4
        return trace
    finally:
        runtime.close()


def test_hybrid_optimized_modes_preserve_state_and_logits():
    path = os.environ.get("MANGO_TEST_HYBRID_MODEL")
    if (os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available()
            or not path or not Path(path).is_dir()):
        pytest.skip("set MANGO_GPU_TESTS=1 and MANGO_TEST_HYBRID_MODEL to a local checkpoint")
    pytest.importorskip("flash_attn")
    pytest.importorskip("flashinfer")
    pytest.importorskip("fla.ops.gated_delta_rule")
    reference = _exercise(path)
    for graph, compile_prefill in ((True, False), (False, True), (True, True)):
        result = _exercise(path, cuda_graph=graph, compile_prefill=compile_prefill)
        rms_errors = []
        for (batch, actual), (baseline_batch, expected) in zip(result, reference, strict=True):
            assert batch == baseline_batch
            delta = (actual - expected).abs()
            rms_errors.append(delta.square().mean().sqrt().item())
            assert delta.max() <= (0.75 if compile_prefill else 0)
        assert max(rms_errors) <= (0.12 if compile_prefill else 0)
        print(f"graph={graph} compile={compile_prefill} max logit RMSE={max(rms_errors):.6f}")


@pytest.mark.parametrize("backend,graph,compile_prefill", [("hash", False, False),
                         ("radix", True, False), ("radix", True, True)])
def test_hybrid_checkpoints_and_preemption_on_real_checkpoint(backend, graph, compile_prefill):
    path = os.environ.get("MANGO_TEST_HYBRID_MODEL")
    if (os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available()
            or not path or not Path(path).is_dir()):
        pytest.skip("set MANGO_GPU_TESTS=1 and MANGO_TEST_HYBRID_MODEL to a local checkpoint")
    for op in ("flash_attn", "flashinfer", "fla.ops.gated_delta_rule"):
        pytest.importorskip(op)
    runtime = SingleGPURuntime(
        ModelRunner.from_pretrained(path, device="cuda:0", rank_local=True),
        RuntimeConfig(
            context_length=1024, num_blocks=4, max_batch_size=1, token_budget=256,
            attention_backend="flash", fast_ops=True, cuda_graph=graph,
            compile_prefill=compile_prefill, prefix_backend=backend, kv_policy="dynamic",
        ),
    )
    prompt = tuple((i * 17 + 11) % 32000 for i in range(513))
    traces = {}

    def sample(logits, requests):
        assert logits.isfinite().all()
        for request, row in zip(requests, logits, strict=True):
            traces.setdefault(request.request_id, []).append(row.float().cpu())
        return torch.tensor([33 + len(r.generated_ids) for r in requests], device=logits.device)

    runtime._sample = sample
    try:
        cold = runtime.add_request(prompt, max_new_tokens=16, ignore_eos=True)
        runtime.run()
        warm = runtime.add_request(prompt, max_new_tokens=16, ignore_eos=True)
        runtime.run()
        assert warm.prefix_hit_tokens == 512
        assert runtime._hybrid_prefix.cached_snapshots == 2
        for evict in (False, True):
            interrupted = runtime.add_request(prompt, max_new_tokens=16, ignore_eos=True)
            while len(interrupted.generated_ids) < 5:
                runtime.step()
            priority = runtime.add_request([14, 21, 35], max_new_tokens=4, priority=2)
            runtime.step()
            assert interrupted.preemptions == 1 and interrupted.recurrent_slot is None
            while not priority.finished:
                runtime.step()
            before = runtime.stats["recomputed_tokens"]
            if evict:
                runtime.clear_prefix_cache()
            runtime.run()
            assert interrupted.prefix_hit_tokens == (0 if evict else 512)
            assert runtime.stats["recomputed_tokens"] - before == (517 if evict else 5)
            assert interrupted.generated_ids == cold.generated_ids
            torch.testing.assert_close(torch.stack(traces[interrupted.request_id]),
                                       torch.stack(traces[cold.request_id]), rtol=0, atol=0)
        assert warm.generated_ids == cold.generated_ids
        torch.testing.assert_close(torch.stack(traces[warm.request_id]),
                                   torch.stack(traces[cold.request_id]), rtol=0, atol=0)
        runtime.clear_prefix_cache()
        assert runtime._recurrent.free_slots == 1 and runtime.pool.manager.free_blocks == 4
        if graph:
            assert runtime.stats["graph_replays"]
        if compile_prefill:
            assert runtime.stats["compiled_prefills"]
    finally:
        runtime.close()


def test_hybrid_prefix_with_concurrent_requests_and_different_prefill_shapes():
    path = os.environ.get("MANGO_TEST_HYBRID_MODEL")
    if (os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available()
            or not path or not Path(path).is_dir()):
        pytest.skip("set MANGO_GPU_TESTS=1 and MANGO_TEST_HYBRID_MODEL to a local checkpoint")
    for op in ("flash_attn", "flashinfer", "fla.ops.gated_delta_rule"):
        pytest.importorskip(op)
    runtime = SingleGPURuntime(
        ModelRunner.from_pretrained(path, device="cuda:0", rank_local=True),
        RuntimeConfig(
            context_length=2048, num_blocks=32, max_batch_size=4, token_budget=512,
            attention_backend="flash", fast_ops=True, cuda_graph=True, prefix_backend="radix",
        ),
    )
    prompt = tuple((i * 17 + 11) % 32000 for i in range(1025))
    traces = {}

    def sample(logits, requests):
        assert logits.isfinite().all()
        for request, row in zip(requests, logits, strict=True):
            traces.setdefault(request.request_id, []).append(row.float().cpu())
        return torch.tensor([33 + len(r.generated_ids) for r in requests], device=logits.device)

    runtime._sample = sample
    try:
        cold = [runtime.add_request(prompt, max_new_tokens=32, ignore_eos=True) for _ in range(4)]
        runtime.run()
        warm = [runtime.add_request(prompt, max_new_tokens=32, ignore_eos=True) for _ in range(4)]
        runtime.run()
        assert all(req.prefix_hit_tokens == 1024 for req in warm)
        worst_rmse = worst_abs = 0.0
        for fresh, cached in zip(cold, warm, strict=True):
            delta = torch.stack(traces[cached.request_id]) - torch.stack(traces[fresh.request_id])
            worst_rmse = max(worst_rmse, delta.square().mean(dim=-1).sqrt().max().item())
            worst_abs = max(worst_abs, delta.abs().max().item())
        print(f"concurrent hybrid cache: max logit RMSE={worst_rmse:.6f}, abs={worst_abs:.6f}")
        assert worst_rmse < 0.15 and worst_abs < 1.0
        runtime.clear_prefix_cache()
        assert runtime._recurrent.free_slots == 4 and runtime.pool.manager.free_blocks == 32
    finally:
        runtime.close()
