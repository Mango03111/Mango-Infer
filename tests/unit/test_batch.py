import pytest

from mango.compute import BatchRequest, ContinuousBatcher


def test_continuous_batcher_admits_and_retires_requests() -> None:
    batcher = ContinuousBatcher(max_batch_size=2, max_num_batched_tokens=10)
    batcher.add(BatchRequest("req-1", (1, 2), max_new_tokens=2))
    batcher.add(BatchRequest("req-2", (3,), max_new_tokens=2))
    batch = batcher.schedule()
    assert [request.request_id for request in batch] == ["req-1", "req-2"]
    batcher.mark_token("req-1", 8, finished=True)
    assert [request.request_id for request in batcher.remove_finished()] == ["req-1"]
    assert batcher.active_count == 1


def test_continuous_batcher_respects_token_budget() -> None:
    batcher = ContinuousBatcher(max_batch_size=4, max_num_batched_tokens=4)
    batcher.add(BatchRequest("req-1", (1, 2, 3), max_new_tokens=2))
    batcher.add(BatchRequest("req-2", (4, 5), max_new_tokens=2))
    assert [request.request_id for request in batcher.schedule()] == ["req-1"]
    assert batcher.waiting_count == 1


def test_continuous_batcher_rejects_duplicate_request() -> None:
    batcher = ContinuousBatcher()
    batcher.add(BatchRequest("req-1", (1,), max_new_tokens=1))
    with pytest.raises(ValueError, match="duplicate"):
        batcher.add(BatchRequest("req-1", (2,), max_new_tokens=1))
