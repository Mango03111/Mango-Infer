import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compare_execution", Path(__file__).parents[2] / "benchmarks/end_to_end/compare_execution.py"
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def dataset(variant="baseline"):
    trial = {
        "elapsed_s": 0.01,
        "generated_tokens": 32,
        "throughput_tok_s": 3200.0,
        "ttft_ms": [1.0],
        "tpot_ms": [0.2],
        "latency_ms": [9.0],
        "inter_token_ms": {"r": [0.2] * 31},
        "output_sha256": "a" * 64,
        "counters": {
            "prefill_tokens": 128,
            "decode_tokens": 31,
            "completed_requests": 1,
            "graph_replays": 0,
            "lookahead_steps": 0,
        },
        "gauges": {
            "worker_requests": 0,
            "unfinished_requests": 0,
            "runtime_retained_results": 0,
            "kv_reserved_blocks": 0,
            "kv_free_blocks": 64,
            "prefix_evictable_blocks": 0,
        },
        "peak_allocated_bytes": 100,
        "resident_allocated_bytes": 90,
        "retained_results": 1,
    }
    record = {
        "mode": "fast",
        "prompt_length": 128,
        "batch_size": 1,
        "scenario": "single",
        "cold": copy.deepcopy(trial),
        "trials": [trial],
        "captures": [],
        "median_throughput_tok_s": 3200.0,
        "median_ttft_ms": 1.0,
        "median_tpot_ms": 0.2,
        "median_latency_ms": 9.0,
    }
    return {
        "config": {
            "modes": ["fast"],
            "prompt_lengths": [128],
            "batch_sizes": [1],
            "scenarios": ["batch"],
            "repeats": 1,
            "output_tokens": 32,
            "variant": variant,
        },
        "records": [record],
        "model": "test",
        "python": "test",
        "torch": "test",
        "cuda": "test",
        "hardware": "test",
        "visible_devices": "2",
        "benchmark_sha256": "test",
        "packages": {},
        "working_tree_dirty": False,
        "source_sha256": variant,
        "revision": variant,
    }


def test_matched_execution_comparison():
    result = comparison.compare(dataset(), dataset("all"))
    assert result["all_checks_passed"]
    assert result["records"][0]["change_percent"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "hash",
        "timing",
        "leak",
        "work",
        "coverage",
        "median",
        "environment",
        "dirty",
        "script",
        "intervals",
        "nan",
    ],
)
def test_execution_comparison_rejects_invalid_measurements(case):
    before, after = dataset(), dataset("all")
    record = after["records"][0]
    trial = record["trials"][0]
    if case == "hash":
        trial["output_sha256"] = "b" * 64
    elif case == "timing":
        trial["throughput_tok_s"] = 123.0
    elif case == "leak":
        trial["gauges"]["kv_free_blocks"] = 63
    elif case == "work":
        trial["counters"]["decode_tokens"] = 0
    elif case == "coverage":
        after["records"] = []
    elif case == "median":
        record["median_latency_ms"] = 0
    elif case == "environment":
        after["torch"] = "other"
    elif case == "dirty":
        before["working_tree_dirty"] = True
    elif case == "script":
        after["benchmark_sha256"] = "other"
    elif case == "intervals":
        trial["inter_token_ms"]["r"] = []
    elif case == "nan":
        trial["elapsed_s"] = float("nan")
    with pytest.raises(ValueError, match="invalid execution comparison"):
        comparison.compare(before, after)
