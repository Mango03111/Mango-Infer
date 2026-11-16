import asyncio
import logging

from mango.observability import ServingStats


class _Engine:
    async def metrics(self):
        return {
            "waiting_requests": 2,
            "unfinished_requests": 1,
            "kv_usage_ratio": 0.25,
            "prefix_hit_ratio": 0.5,
            "prefix_query_tokens": 10,
            "prefix_hit_tokens": 5,
            "preemptions": 1,
            "recomputed_tokens": 3,
        }


def test_online_stats_are_request_triggered_and_flush_final(caplog):
    async def run():
        caplog.set_level(logging.INFO, logger="mango.serving")
        stats = ServingStats(_Engine(), interval=0.01)
        await asyncio.sleep(0.02)
        assert not [r for r in caplog.records if r.message == "online stats"]
        await stats.begin("r1", kind="chat", prompt_tokens=4)
        await stats.observe("r1", token_count=3)
        await asyncio.sleep(0.02)
        await stats.finish("r1", status="finished", finish_reason="length")
        online = [r for r in caplog.records if r.message == "online stats"]
        assert online
        assert any(getattr(r, "fields", {}).get("final") is True for r in online)
        assert stats.active_count == 0

    asyncio.run(run())


def test_invalid_or_non_generation_activity_does_not_enter_stats():
    async def run():
        stats = ServingStats(_Engine(), interval=0.01)
        assert stats.active_count == 0
        await stats.observe("health", token_count=1)
        await stats.finish("health", status="finished")
        assert stats.active_count == 0

    asyncio.run(run())


def test_serving_metrics_are_bounded_and_exportable():
    from mango.observability.metrics import ServingMetrics

    metrics = ServingMetrics()
    metrics.begin_request()
    metrics.finish_request(
        kind="chat", status="finished", prompt_tokens=4, generation_tokens=3,
        duration_seconds=0.2, ttft_seconds=0.03, tpot_seconds=0.08,
    )
    snapshot = metrics.snapshot()
    assert snapshot["counters"]["requests_total{kind=\"chat\",status=\"finished\"}"] == 1
    assert snapshot["gauges"]["active_requests"] == 0
    assert snapshot["histograms"]["request_duration_seconds"]["count"] == 1
    exposition = metrics.prometheus()
    assert 'mango_requests_total{kind="chat",status="finished"} 1' in exposition
    assert "mango_time_to_first_token_seconds_bucket" in exposition
