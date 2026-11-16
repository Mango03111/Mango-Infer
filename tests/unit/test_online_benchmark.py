import argparse

from benchmarks.throughput.online import Sample, _payload, percentile, summarize


def test_percentile_uses_nearest_rank_and_empty_is_none():
    assert percentile([], 0.5) is None
    assert percentile([0.3, 0.1, 0.2], 0.5) == 0.2
    assert percentile([0.3, 0.1, 0.2], 0.99) == 0.3


def test_online_summary_uses_external_wall_window_for_concurrency():
    samples = [
        Sample(True, 200, 0.4, 0.1, 0.01, 4, 100, 4),
        Sample(True, 200, 0.5, 0.2, 0.02, 4, 100, 4),
        Sample(False, 500, 0.1, None, None, None, 10, 0, "error"),
    ]
    summary = summarize(samples, 0.5)
    assert summary["successful"] == 2
    assert summary["failed"] == 1
    assert summary["throughput_req_s"] == 4.0
    assert summary["throughput_output_tok_s"] == 16.0
    assert summary["ttft_s"]["p50"] == 0.1


def test_payloads_keep_interface_and_stream_boundaries():
    base = {"interface": "native", "model": "qwen", "stream": True, "output_tokens": 8,
            "prompt": "hello", "prompt_repeats": 1, "stream_interval": 4}
    args = argparse.Namespace(**base)
    payload = _payload(args)
    assert payload["stream"] is True and payload["stream_options"]["interval"] == 4
    args.interface = "chat"
    payload = _payload(args)
    assert payload["messages"][0]["content"] == "hello"
    assert payload["thinking"] is False and payload["stream_options"]["include_usage"] is True
