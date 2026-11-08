"""Model-level validation. Enable explicitly on a free CUDA device."""

import os
from pathlib import Path

import pytest
import torch

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime

pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1", reason="set MANGO_GPU_TESTS=1 on a free CUDA device"
)


@pytest.fixture(scope="module")
def runner():
    path = Path(os.environ.get("MANGO_TEST_MODEL", "/home/antl/llm_model/Qwen3-0.6B"))
    if not torch.cuda.is_available() or not path.is_dir():
        pytest.skip("CUDA and a local Qwen3 checkpoint are required")
    return ModelRunner.from_pretrained(path, device="cuda:0")


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"attention_backend": "flash"},
        {"attention_backend": "flash", "fast_ops": True},
        {"attention_backend": "flash", "fast_ops": True, "cuda_graph": True},
        {"attention_backend": "flash", "fast_ops": True, "compile_prefill": True},
        {
            "attention_backend": "flash",
            "fast_ops": True,
            "cuda_graph": True,
            "compile_prefill": True,
            "async_decode": True,
        },
    ],
)
def test_native_modes_match_reference(runner, options):
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=1024, num_blocks=8, max_batch_size=2, token_budget=1024, **options
        ),
    )
    prompts = [[1, 2, 3, 4], [7, 8, 9]]
    expected = [
        runner.generate(torch.tensor([ids], device=runner.device), max_new_tokens=8)
        for ids in prompts
    ]
    try:
        requests = [runtime.add_request(ids, max_new_tokens=8, ignore_eos=True) for ids in prompts]
        runtime.run()
        assert [tuple(r.generated_ids) for r in requests] == expected
        assert runtime.pool.manager.free_blocks == 8
        if options.get("cuda_graph"):
            assert runtime.stats["graph_replays"] > 0
        if options.get("compile_prefill"):
            assert runtime.stats["compiled_prefills"] > 0
        if options.get("async_decode"):
            assert runtime.stats["lookahead_steps"] > 0
    finally:
        runtime.close()


def test_paged_logits_and_chunked_prefill(runner):
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=1024,
            num_blocks=8,
            max_batch_size=2,
            token_budget=128,
            attention_backend="flash",
        ),
    )
    ids = [13, 14, 15] * 87  # Cross a physical page and a prefill chunk boundary.
    req = runtime.add_request(ids, max_new_tokens=8, ignore_eos=True)
    expected = runner.generate(torch.tensor([ids], device=runner.device), max_new_tokens=8)
    try:
        runtime.step()
        assert req.cached_tokens == 128 and not req.generated_ids
        runtime.run()
        assert tuple(req.generated_ids) == expected
        assert runtime.pool.manager.free_blocks == 8
    finally:
        runtime.close()


def test_async_eos_fence_and_membership_changes(runner):
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=1024,
            num_blocks=8,
            max_batch_size=2,
            attention_backend="flash",
            cuda_graph=True,
            async_decode=True,
        ),
    )
    # Choose the second reference token as EOS so that the ahead path is active.
    ids = [1, 3, 5, 7]
    expected = runner.generate(torch.tensor([ids], device=runner.device), max_new_tokens=4)
    runtime.eos = {expected[1]}
    try:
        first = runtime.add_request(ids, max_new_tokens=6)
        runtime.step()  # Prefill.
        if not first.finished:
            runtime.step()  # Pending decode.
        second = runtime.add_request([4, 6], max_new_tokens=3, ignore_eos=True)
        runtime.run()
        assert first.finish_reason == "eos"
        assert first.generated_ids == list(expected[: first.generated_ids.index(expected[1]) + 1])
        assert len(second.generated_ids) == 3
        assert runtime.pool.manager.free_blocks == 8
    finally:
        runtime.close()


@pytest.mark.parametrize("scenario", ["page-boundary", "eos-lookahead", "cancel-pending"])
def test_graph_lifetime_boundaries(runner, scenario):
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=1024,
            num_blocks=8,
            max_batch_size=2,
            attention_backend="flash",
            cuda_graph=True,
            async_decode=True,
        ),
    )
    ids = [1, 3, 5, 7] if scenario != "page-boundary" else [13, 14, 15] * 85
    expected = runner.generate(torch.tensor([ids], device=runner.device), max_new_tokens=8)
    try:
        if scenario == "eos-lookahead":
            runtime.eos = {expected[1]}
        req = runtime.add_request(ids, max_new_tokens=8, ignore_eos=(scenario != "eos-lookahead"))
        runtime.step()
        if scenario == "cancel-pending":
            runtime.step()
            assert runtime._pending is not None
            runtime.cancel(req.request_id)
            runtime.run()
            assert req.finish_reason == "cancelled"
        else:
            runtime.run()
            if scenario == "eos-lookahead":
                assert req.generated_ids == list(expected[:2])
                assert runtime.stats["lookahead_steps"] > 0
                assert req.finish_reason == "eos"
            else:
                assert tuple(req.generated_ids) == expected
        assert runtime.pool.manager.free_blocks == 8
        runtime.eos = set()
        later = runtime.add_request([2, 4, 6], max_new_tokens=3, ignore_eos=True)
        runtime.run()
        assert tuple(later.generated_ids) == runner.generate(
            torch.tensor([[2, 4, 6]], device=runner.device), max_new_tokens=3
        )
        assert runtime.pool.manager.free_blocks == 8
    finally:
        runtime.close()
