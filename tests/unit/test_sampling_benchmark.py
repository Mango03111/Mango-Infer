import copy

import pytest

from benchmarks.end_to_end.compare_sampling import check_interfaces, compare
from tests.unit.test_execution_benchmark import dataset


def test_greedy_baseline_preserves_preceding_optimizations():
    before, after = dataset("all"), dataset("all")
    before["config"]["out"] = "before.json"
    after["config"]["out"] = "after.json"
    before["variant_flags"] = after["variant_flags"] = {"gpu_metadata": True}
    result = compare(before, after)
    assert result["all_checks_passed"]
    before["variant_flags"] = {"gpu_metadata": False}
    with pytest.raises(ValueError):
        compare(before, after)


def interface_data():
    trial = {
        "elapsed_s": 0.1,
        "throughput_tok_s": 40,
        "generated_tokens": 4,
        "ttft_ms": 10,
        "output_sha256": "a",
        "text_sha256": "b",
        "metrics": {
            "worker_requests": 0,
            "unfinished_requests": 0,
            "kv_reserved_blocks": 0,
            "runtime_retained_results": 0,
            "kv_free_blocks": 64,
            "retained_results": 1,
        },
    }
    records = []
    for interface in ("offline", "async"):
        for policy in ("greedy", "filtered"):
            records.append(
                {
                    "mode": "graph",
                    "interface": interface,
                    "policy": policy,
                    "cold": copy.deepcopy(trial),
                    "trials": [copy.deepcopy(trial)],
                    "median_elapsed_ms": 100,
                    "median_throughput_tok_s": 40,
                    "latency_overhead_vs_offline_percent": 0,
                }
            )
    return {
        "config": {
            "modes": ["graph"],
            "interfaces": ["offline", "async"],
            "repeats": 1,
            "output_tokens": 4,
        },
        "records": records,
        "source_sha256": "test",
    }


def test_interface_validation_and_negative_cases():
    data = interface_data()
    assert check_interfaces(data)["all_checks_passed"]
    for field, value in [
        ("elapsed_s", 0),
        ("throughput_tok_s", 2),
        ("output_sha256", "bad"),
        ("ttft_ms", 200),
        ("generated_tokens", 2),
    ]:
        bad = copy.deepcopy(data)
        bad["records"][-1]["trials"][0][field] = value
        with pytest.raises(ValueError):
            check_interfaces(bad)
    bad = copy.deepcopy(data)
    bad["records"][-1]["trials"][0]["metrics"]["kv_free_blocks"] = 63
    with pytest.raises(ValueError):
        check_interfaces(bad)
