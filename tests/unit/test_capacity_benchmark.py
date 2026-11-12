"""Reject capacity speedups measured with different outputs or missing work."""

from copy import deepcopy

import pytest

from benchmarks.end_to_end.compare_capacity import compare


def artifacts():
    before = {
        "model": "model",
        "python": "3.12",
        "torch": "same",
        "cuda": "same",
        "hardware": "same",
        "visible_devices": "2",
        "benchmark_sha256": "same",
        "source_sha256": "before",
        "revision": "baseline",
        "config": {
            "modes": ["graph"],
            "blocks": [6],
            "backends": ["hash"],
            "policies": ["reserved"],
            "repeats": 1,
            "warmup": 1,
        },
        "records": [],
    }
    after = deepcopy(before)
    after["config"]["policies"] = ["reserved", "dynamic"]
    after["source_sha256"] = "after"
    for dataset in (before, after):
        for policy in dataset["config"]["policies"]:
            for scenario in ("shared", "pressure", "priority"):
                trial = {
                    "prompt_tokens_per_request": 256 if scenario == "pressure" else 513,
                    "output_sha256": scenario,
                    "elapsed_s": 1.0,
                    "throughput_tok_s": 128.0,
                    "ttft_ms": [100] * 4,
                    "latency_ms": [900] * 4,
                    "priority_ttft_ms": [100] * 3 if scenario == "priority" else [],
                    "counters": {
                        "prefill_tokens": 4 * (256 if scenario == "pressure" else 513),
                        "decode_tokens": 124,
                        "saved_prefill_tokens": 0,
                        "prefix_hit_tokens": 0,
                        "recomputed_tokens": 0,
                        "recompute_cache_hit_tokens": 0,
                        "preemptions": 0,
                        "resumed_requests": 0,
                        "completed_requests": 4,
                        "queue_wait_seconds": 0.2,
                    },
                    "final_gauges": {
                        "kv_free_blocks": 6,
                        "prefix_evictable_blocks": 0,
                        "kv_reserved_blocks": 0,
                        "worker_requests": 0,
                        "unfinished_requests": 0,
                    },
                }
                dataset["records"].append(
                    {
                        "mode": "graph",
                        "blocks": 6,
                        "backend": "hash",
                        "scenario": scenario,
                        "policy": policy,
                        "trials": [trial],
                        "median_throughput_tok_s": 128.0,
                        "median_ttft_ms": 100,
                    }
                )
    return before, after


def test_every_capacity_workload_is_validated():
    result = compare(*artifacts())
    assert result["all_checks_passed"] and len(result["records"]) == 6


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("output_sha256", "wrong", "output hash mismatch"),
        ("elapsed_s", 0.5, "timing/TPS"),
        ("latency_ms", [90] * 4, "TTFT exceeds"),
        ("ttft_ms", [100, 100], "invalid ttft"),
    ],
)
def test_capacity_comparison_rejects_false_results(field, value, error):
    before, after = artifacts()
    after["records"][0]["trials"][0][field] = value
    with pytest.raises(ValueError, match=error):
        compare(before, after)


@pytest.mark.parametrize(
    "metric,value,error",
    [
        ("completed_requests", 3, "completion"),
        ("recomputed_tokens", 1, "computed token accounting"),
        ("prefix_hit_tokens", 1, "hit metrics"),
        ("preemptions", -1, "preemption counts"),
    ],
)
def test_capacity_comparison_checks_execution_counters(metric, value, error):
    before, after = artifacts()
    after["records"][0]["trials"][0]["counters"][metric] = value
    with pytest.raises(ValueError, match=error):
        compare(before, after)


def test_capacity_comparison_rejects_leaks_coverage_and_different_benchmark():
    before, after = artifacts()
    after["records"][0]["trials"][0]["final_gauges"]["kv_free_blocks"] = 5
    with pytest.raises(ValueError, match="KV page leak"):
        compare(before, after)
    before, after = artifacts()
    after["records"].pop()
    with pytest.raises(ValueError, match="coverage"):
        compare(before, after)
    before, after = artifacts()
    after["benchmark_sha256"] = "other"
    with pytest.raises(ValueError, match="benchmark_sha256"):
        compare(before, after)
