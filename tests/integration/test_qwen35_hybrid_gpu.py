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
