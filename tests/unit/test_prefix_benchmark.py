"""Reject misleading comparisons even when a reported TPS appears better."""

from copy import deepcopy

import pytest

from benchmarks.end_to_end.compare_prefix import compare


def artifacts():
    before = {
        "model": "model",
        "python": "3.12",
        "torch": "same",
        "cuda": "same",
        "hardware": "same",
        "visible_devices": "2",
        "benchmark_sha256": "same",
        "revision": "baseline",
        "source_sha256": "before",
        "records": [],
        "config": {
            "modes": ["eager"],
            "prompt_lengths": [512],
            "batch_sizes": [1],
            "output_tokens": 32,
            "repeats": 1,
            "warmup": 1,
            "backends": ["none"],
        },
    }
    after = deepcopy(before)
    after["source_sha256"] = "after"
    after["config"]["backends"] = ["none", "hash", "radix"]
    for dataset in (before, after):
        for backend in dataset["config"]["backends"]:
            for scenario in ("cold", "repeat", "fork"):
                hit = 256 if backend != "none" and scenario != "cold" else 0
                trial = {
                    "output_sha256": scenario,
                    "completed_requests": 1,
                    "prefix_hit_tokens": hit,
                    "saved_prefill_tokens": hit,
                    "prefill_tokens": 512 - hit,
                    "decode_tokens": 31,
                    "throughput_tok_s": 32.0,
                    "elapsed_s": 1.0,
                    "ttft_ms": [10.0],
                    "final_gauges": {
                        "kv_free_blocks": 32,
                        "prefix_evictable_blocks": 0,
                        "kv_reserved_blocks": 0,
                        "worker_requests": 0,
                        "unfinished_requests": 0,
                    },
                }
                dataset["records"].append(
                    {
                        "mode": "eager",
                        "prompt_length": 512,
                        "batch_size": 1,
                        "scenario": scenario,
                        "backend": backend,
                        "trials": [trial],
                        "median_throughput_tok_s": 32.0,
                        "median_ttft_ms": 10.0,
                    }
                )
    return before, after


def test_comparison_checks_every_backend_and_counts_saved_work():
    before, after = artifacts()
    result = compare(before, after)
    assert len(result["records"]) == 9
    assert result["all_output_hashes_match"]
    repeated = next(
        r for r in result["records"] if r["backend"] == "hash" and r["scenario"] == "repeat"
    )
    assert repeated["saved_prefill_tokens"] == 256
    assert repeated["prefix_hit_ratio"] == 0.5


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("output_sha256", "changed", "output mismatch"),
        ("prefix_hit_tokens", 1, "prefix hits"),
        ("prefill_tokens", 1, "Prefill work"),
        ("completed_requests", 2, "completion count"),
        ("decode_tokens", 32, "Decode work"),
        ("elapsed_s", 0.5, "elapsed time/TPS"),
    ],
)
def test_comparison_rejects_incorrect_output_or_work_metrics(field, value, message):
    before, after = artifacts()
    after["records"][0]["trials"][0][field] = value
    with pytest.raises(ValueError, match=message):
        compare(before, after)


def test_comparison_rejects_leaked_kv_and_missing_workload():
    before, after = artifacts()
    after["records"][0]["trials"][0]["final_gauges"]["kv_free_blocks"] = 31
    with pytest.raises(ValueError, match="KV page leak"):
        compare(before, after)
    before, after = artifacts()
    after["records"].pop()
    with pytest.raises(ValueError, match="missing or duplicate"):
        compare(before, after)


def test_comparison_rejects_different_benchmark_and_misreported_medians():
    before, after = artifacts()
    after["benchmark_sha256"] = "changed"
    with pytest.raises(ValueError, match="different benchmark"):
        compare(before, after)
    before, after = artifacts()
    after["records"][0]["median_throughput_tok_s"] = 64
    with pytest.raises(ValueError, match="wrong TPS median"):
        compare(before, after)
    before, after = artifacts()
    after["records"][0]["median_ttft_ms"] = 1
    with pytest.raises(ValueError, match="wrong TTFT median"):
        compare(before, after)
