from copy import deepcopy

import pytest

from benchmarks.end_to_end.compare_serving import ENVIRONMENT_KEYS, summarize


def runs():
    base = dict.fromkeys(ENVIRONMENT_KEYS, "same")
    base.update(
        repeats=1, warmup=1, benchmark_sha256="harness", revision="revision",
        working_tree_dirty=False, external_traffic_detected=False,
        correctness_checks={"disconnect_cancelled": True},
    )
    common = {
        "prompt_tokens": 17, "output_tokens": 32, "token_sha256": "tokens",
        "text_sha256": "text", "terminal_events": 1, "kv_free_blocks": 32, "trial": 0,
        "decode_calls": 32, "elapsed_s": 0.1, "throughput_tok_s": 320, "ttft_ms": 10,
        "first_text_ms": 11, "body_bytes": 1000, "frames": 32,
        "client_cpu_ms": 1, "server_cpu_ms": 90, "decode_ms": 1,
    }
    before = {**base, "source_sha256": "before", "records": [{**common, "case": "baseline"}]}
    after = {**base, "source_sha256": "after", "working_tree_dirty": True,
             "records": [{**common, "case": case} for case in (
                 "delta:1", "delta:4", "delta:8", "legacy:1",
             )]}
    return before, after


def compare(before, after):
    return summarize([before], [after], baseline_hash="before", candidate_hash="after",
                     benchmark_hash="harness")


def test_comparison_checks_output_source_and_coverage_before_reporting():
    before, after = runs()
    result = compare(before, after)
    assert result["timed_requests"] == 5 and result["all_output_hashes_match"]
    assert len(result["rows"]) == 5
    assert all(row["samples"] == 1 for row in result["rows"])
    assert all(row["throughput_tok_s_change_percent"] == 0 for row in result["rows"])


@pytest.mark.parametrize("change", [
    {"external_traffic_detected": True}, {"source_sha256": "stale"}, {"torch": "other"},
])
def test_comparison_refuses_invalid_provenance(change):
    before, after = runs()
    after.update(change)
    with pytest.raises(ValueError):
        compare(before, after)


@pytest.mark.parametrize("field,value", [
    ("text_sha256", "other"), ("terminal_events", 2), ("kv_free_blocks", 31),
    ("decode_calls", 31), ("trial", -1),
])
def test_comparison_refuses_incomplete_or_different_outputs(field, value):
    before, after = runs()
    after["records"][0][field] = value
    with pytest.raises(ValueError):
        compare(before, after)


def test_comparison_refuses_missing_samples_or_shapes():
    before, after = runs()
    for candidate in (
        {**after, "records": after["records"][:-1]},
        {**after, "records": after["records"] + [deepcopy(after["records"][0])]},
        {**after, "records": [{**r, "prompt_tokens": 18} for r in after["records"]]},
    ):
        with pytest.raises(ValueError):
            compare(before, candidate)
