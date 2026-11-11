from mango.control import Request, RequestStatus, Scheduler
from mango.engine import Engine, EngineArgs


def test_engine_submits_request_to_scheduler() -> None:
    engine = Engine(EngineArgs(model="Qwen3-0.6B"))
    request_id = engine.submit("hello", max_new_tokens=4)

    request = engine.next_request()
    assert request is not None
    assert request.request_id == request_id
    assert request.status == RequestStatus.WAITING


def test_scheduler_enforces_request_lifecycle() -> None:
    scheduler = Scheduler()
    request = Request("req-1", "hello")
    scheduler.submit(request)

    for status in (
        RequestStatus.PREFILLING,
        RequestStatus.KV_READY,
        RequestStatus.DECODE_READY,
        RequestStatus.DECODING,
        RequestStatus.FINISHED,
    ):
        scheduler.transition(request.request_id, status)

    assert request.is_finished


def test_scheduler_rejects_invalid_transition() -> None:
    scheduler = Scheduler()
    request = Request("req-1", "hello")
    scheduler.submit(request)

    try:
        scheduler.transition(request.request_id, RequestStatus.DECODING)
    except ValueError as exc:
        assert "invalid transition" in str(exc)
    else:
        raise AssertionError("invalid transition was accepted")


def test_scheduler_eviction_never_discards_active_requests():
    import pytest

    scheduler = Scheduler(max_completed_requests=1)
    active = Request("active", "hello")
    scheduler.submit(active)
    for index in range(10):
        request = Request(str(index), "hello")
        scheduler.submit(request)
        scheduler.transition(request.request_id, RequestStatus.CANCELLED)
    assert scheduler.get("active") is active
    assert scheduler.active_count == 1
    assert scheduler.completed_count == 1
    assert tuple(scheduler._waiting) == ("active",)
    with pytest.raises(KeyError):
        scheduler.get("0")


def test_request_rejects_nonfinite_temperature():
    import pytest

    for value in (float("nan"), float("inf"), -1):
        with pytest.raises(ValueError, match="temperature"):
            Request("bad", "hello", temperature=value)
