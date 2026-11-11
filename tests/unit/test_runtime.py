import pytest
import torch

from mango.compute.runtime import RuntimeConfig, SingleGPURuntime


def make_runtime(runner, **kwargs):
    config = {
        "context_length": 64,
        "block_size": 2,
        "num_blocks": 32,
        "max_batch_size": 4,
        "token_budget": 4,
    }
    config.update(kwargs)
    return SingleGPURuntime(runner, RuntimeConfig(**config))


def test_paged_prefill_and_decode_logits_match_full_reference(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner)
    req = runtime.add_request([1, 4, 8], max_new_tokens=4, ignore_eos=True)
    tensors, mq, mk = runtime._metadata([req], [3])
    with torch.inference_mode():
        actual = runtime.model.logits(runtime.model(*tensors, True, mq, mk))
    reference = tiny_dense_runner.forward(torch.tensor([[1, 4, 8]]), use_cache=False).logits[0]
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
    req.cached_tokens = 3
    req.generated_ids.append(7)
    tensors, mq, mk = runtime._metadata([req], [1])
    with torch.inference_mode():
        actual = runtime.model.logits(runtime.model(*tensors, False, mq, mk))[0]
    reference = tiny_dense_runner.forward(torch.tensor([[1, 4, 8, 7]]), use_cache=False).logits[
        0, -1
    ]
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
    assert len(runtime.pool.table(req.request_id)) == 2
    runtime.close()
    assert runtime.pool.manager.free_blocks == 32


def test_chunked_batch_matches_independent_generation_and_admits_arrivals(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, token_budget=2, max_batch_size=2)
    first = runtime.add_request([1, 2, 3, 4, 5], max_new_tokens=4, ignore_eos=True)
    runtime.step()
    assert first.cached_tokens == 2
    later = runtime.add_request([6, 7, 8], max_new_tokens=3, ignore_eos=True)
    third = runtime.add_request([3], max_new_tokens=2, ignore_eos=True)
    runtime.run()
    for req in (first, later, third):
        expected = tiny_dense_runner.generate(
            torch.tensor([req.prompt_ids]), max_new_tokens=req.max_new_tokens
        )
        assert tuple(req.generated_ids) == expected
        assert req.finish_reason == "length"
    assert runtime.stats["max_active"] == 2
    assert runtime.stats["prefill_tokens"] == 9
    assert runtime.pool.manager.free_blocks == 32
    assert runtime._reserved == 0


def test_kv_reservations_queue_requests_without_oom(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, num_blocks=3)
    one = runtime.add_request([1, 2, 3], max_new_tokens=2, ignore_eos=True)
    two = runtime.add_request([4], max_new_tokens=2, ignore_eos=True)
    runtime.run()
    assert one.finished and two.finished
    assert runtime.stats["max_active"] == 1
    assert runtime.pool.manager.free_blocks == 3


def test_cancel_and_limits(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner)
    req = runtime.add_request([1, 2], max_new_tokens=4)
    runtime.step()
    runtime.cancel(req.request_id)
    assert req.finish_reason == "cancelled"
    assert runtime.pool.manager.free_blocks == 32
    with pytest.raises(ValueError, match="context_length"):
        runtime.add_request([1] * 63, max_new_tokens=2)
    with pytest.raises(ValueError, match="vocabulary"):
        runtime.add_request([64])
    with pytest.raises(ValueError):
        runtime.add_request([1], temperature=float("nan"))
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.add_request([1])


def test_eos_releases_pages(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner)
    next_id = tiny_dense_runner.generate(torch.tensor([[2, 3]]), max_new_tokens=1)[0]
    runtime.eos = {next_id}
    req = runtime.add_request([2, 3], max_new_tokens=4)
    runtime.run()
    assert req.generated_ids == [next_id]
    assert req.finish_reason == "eos"
    assert runtime.pool.manager.free_blocks == 32


def test_failure_releases_all_requests(tiny_dense_runner, monkeypatch):
    runtime = make_runtime(tiny_dense_runner)
    req = runtime.add_request([1], max_new_tokens=2)

    def fail(*args, **kwargs):
        raise RuntimeError("injected execution failure")

    monkeypatch.setattr(runtime, "_execute", fail)
    with pytest.raises(RuntimeError, match="injected"):
        runtime.step()
    assert req.finish_reason == "failed"
    assert runtime.pool.manager.free_blocks == 32
    assert not runtime.has_unfinished()


def test_decode_budget_counts_new_tokens_not_history(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, token_budget=2)
    req = runtime.add_request([1] * 20, max_new_tokens=3, ignore_eos=True)
    runtime.run()
    assert runtime.stats["prefill_tokens"] == 20
    assert runtime.stats["decode_tokens"] == 2
    assert len(req.generated_ids) == 3


def test_attention_cannot_change_another_requests_pages(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner)
    one = runtime.add_request([1, 2], max_new_tokens=4, ignore_eos=True)
    two = runtime.add_request([3, 4], max_new_tokens=4, ignore_eos=True)
    runtime.step()
    pages = runtime.pool.table(two.request_id)
    before = runtime.pool.key_cache[:, list(pages)].clone()
    with torch.inference_mode():
        runtime._execute([one], [1], prefill=False)
    torch.testing.assert_close(runtime.pool.key_cache[:, list(pages)], before, equal_nan=True)
    runtime.close()


def test_runtime_history_is_bounded_and_ids_remain_monotonic(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, max_completed_requests=3)
    try:
        for index in range(100):
            request = runtime.add_request([1], max_new_tokens=1, ignore_eos=True)
            assert request.request_id == f"runtime-{index + 1}"
            assert runtime.run() == [request]
            assert not runtime.requests
            assert len(runtime._completed) <= 3
        runtime.cancel(request.request_id)  # Repeated cancel of a retained result.
        runtime.forget(request.request_id)
        assert request.request_id not in runtime._completed
        assert runtime.pool.manager.free_blocks == 32
        assert not runtime.waiting and not runtime.active
    finally:
        runtime.close()
    assert not runtime._completed


def test_runtime_rejects_forgetting_live_request_and_close_is_idempotent(tiny_dense_runner):
    runtime = make_runtime(tiny_dense_runner, max_batch_size=1)
    requests = [runtime.add_request([1, 2], max_new_tokens=4) for _ in range(3)]
    runtime.step()
    with pytest.raises(ValueError, match="unfinished"):
        runtime.forget(requests[0].request_id)
    runtime.close()
    runtime.close()
    assert all(request.finish_reason == "cancelled" for request in requests)
    assert not runtime.requests and not runtime.waiting and not runtime.active
    assert runtime.pool.manager.free_blocks == 32
    assert runtime._reserved == 0
