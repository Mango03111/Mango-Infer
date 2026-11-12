"""Validate and compare prefix benchmark artifacts from two revisions."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _require(condition, message):
    if not condition:
        raise ValueError(f"invalid prefix benchmark comparison: {message}")


def _key(record, *, backend=True):
    names = ("mode", "prompt_length", "batch_size", "scenario")
    return tuple(record[name] for name in names) + ((record["backend"],) if backend else ())


def compare(before: dict, after: dict) -> dict:
    for name in (
        "model",
        "python",
        "torch",
        "cuda",
        "hardware",
        "visible_devices",
        "benchmark_sha256",
    ):
        _require(before[name] == after[name], f"different {name}")
    for name in before["config"]:
        if name not in {"out", "backends"}:
            _require(before["config"][name] == after["config"][name], f"different config {name}")
    _require(before["config"]["backends"] == ["none"], "baseline must use none")
    _require(
        set(after["config"]["backends"]) == {"none", "hash", "radix"},
        "after must include all backends",
    )
    old = {_key(r, backend=False): r for r in before["records"]}
    new = {_key(r): r for r in after["records"]}
    expected = {
        (mode, length, batch, scenario)
        for mode in before["config"]["modes"]
        for length in before["config"]["prompt_lengths"]
        for batch in before["config"]["batch_sizes"]
        for scenario in ("cold", "repeat", "fork")
    }
    _require(
        set(old) == expected and len(old) == len(before["records"]),
        "missing or duplicate baseline workloads",
    )
    _require(
        set(new) == {k + (backend,) for k in expected for backend in ("none", "hash", "radix")}
        and len(new) == len(after["records"]),
        "missing or duplicate after workloads",
    )
    records = []
    for key, current in new.items():
        baseline = old[key[:-1]]
        uncached = new[key[:-1] + ("none",)]
        length, batch = current["prompt_length"], current["batch_size"]
        hashes = {t["output_sha256"] for r in (baseline, current, uncached) for t in r["trials"]}
        _require(len(hashes) == 1, f"output mismatch: {key}")
        for dataset, record in ((before, baseline), (after, current), (after, uncached)):
            _require(len(record["trials"]) == dataset["config"]["repeats"], "wrong trial count")
            expected_hit = (
                (length - 1) // 256 * 256 * batch
                if record["backend"] != "none" and record["scenario"] != "cold"
                else 0
            )
            for trial in record["trials"]:
                _require(trial["completed_requests"] == batch, f"completion count: {key}")
                _require(
                    trial["prefix_hit_tokens"] == trial["saved_prefill_tokens"] == expected_hit,
                    f"incorrect prefix hits: {key}",
                )
                _require(
                    trial["prefill_tokens"] == length * batch - expected_hit,
                    f"incorrect Prefill work: {key}",
                )
                _require(
                    trial["decode_tokens"] == batch * (dataset["config"]["output_tokens"] - 1),
                    f"Decode work missing: {key}",
                )
                _require(
                    trial["elapsed_s"] > 0
                    and abs(
                        trial["throughput_tok_s"]
                        - batch * dataset["config"]["output_tokens"] / trial["elapsed_s"]
                    )
                    < 1e-6,
                    f"inconsistent elapsed time/TPS: {key}",
                )
                _require(
                    len(trial["ttft_ms"]) == batch
                    and all(0 <= t <= trial["elapsed_s"] * 1000 for t in trial["ttft_ms"]),
                    f"invalid TTFT: {key}",
                )
                gauges = trial["final_gauges"]
                _require(
                    gauges["kv_free_blocks"] + gauges["prefix_evictable_blocks"] == 32,
                    f"KV page leak: {key}",
                )
                _require(
                    all(
                        gauges[n] == 0
                        for n in ("kv_reserved_blocks", "worker_requests", "unfinished_requests")
                    ),
                    f"live requests after completion: {key}",
                )
            median = statistics.median(t["throughput_tok_s"] for t in record["trials"])
            _require(abs(median - record["median_throughput_tok_s"]) < 1e-9, "wrong TPS median")
            ttft = statistics.median(statistics.median(t["ttft_ms"]) for t in record["trials"])
            _require(abs(ttft - record["median_ttft_ms"]) < 1e-9, "wrong TTFT median")
        bps, aps, nps = (r["median_throughput_tok_s"] for r in (baseline, current, uncached))
        bt, at, nt = (r["median_ttft_ms"] for r in (baseline, current, uncached))
        trial = current["trials"][0]
        records.append(
            {
                **{
                    n: current[n]
                    for n in ("mode", "backend", "prompt_length", "batch_size", "scenario")
                },
                "before_tok_s": bps,
                "after_none_tok_s": nps,
                "after_tok_s": aps,
                "change_vs_baseline_percent": (aps / bps - 1) * 100,
                "change_vs_none_percent": (aps / nps - 1) * 100,
                "before_ttft_ms": bt,
                "after_none_ttft_ms": nt,
                "after_ttft_ms": at,
                "ttft_reduction_vs_baseline_percent": (1 - at / bt) * 100,
                "ttft_reduction_vs_none_percent": (1 - at / nt) * 100,
                "prefill_tokens": trial["prefill_tokens"],
                "saved_prefill_tokens": trial["saved_prefill_tokens"],
                "prefix_hit_ratio": trial["prefix_hit_tokens"] / (length * batch),
                "output_sha256": next(iter(hashes)),
                "checks_passed": True,
            }
        )
    return {
        "baseline_revision": before["revision"],
        "before_source_sha256": before["source_sha256"],
        "after_source_sha256": after["source_sha256"],
        "benchmark_sha256": after["benchmark_sha256"],
        "all_output_hashes_match": True,
        "all_resource_checks_pass": True,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(Path(args.before).read_text()), json.loads(Path(args.after).read_text())
    )
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"validated {len(result['records'])} workloads: outputs and resource checks pass")


if __name__ == "__main__":
    main()
