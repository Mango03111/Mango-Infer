"""Validate capacity benchmark outputs and compare equivalent workload groups."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(f"invalid capacity comparison: {message}")


def key(record, policy=True):
    return tuple(record[n] for n in ("mode", "blocks", "backend", "scenario")) + (
        (record["policy"],) if policy else ()
    )


def compare(before, after):
    for name in (
        "model",
        "python",
        "torch",
        "cuda",
        "hardware",
        "visible_devices",
        "benchmark_sha256",
    ):
        require(before[name] == after[name], f"different {name}")
    for name in before["config"]:
        if name not in {"out", "policies"}:
            require(before["config"][name] == after["config"][name], f"different config {name}")
    require(before["config"]["policies"] == ["reserved"], "baseline must use reserved")
    require(set(after["config"]["policies"]) == {"reserved", "dynamic"}, "missing after policies")
    expected = {
        (m, b, c, s)
        for m in before["config"]["modes"]
        for b in before["config"]["blocks"]
        for c in before["config"]["backends"]
        for s in ("shared", "pressure", "priority")
    }
    old = {key(r, False): r for r in before["records"]}
    new = {key(r): r for r in after["records"]}
    require(
        set(old) == expected and len(old) == len(before["records"]), "baseline workload coverage"
    )
    require(
        set(new) == {k + (p,) for k in expected for p in ("reserved", "dynamic")}
        and len(new) == len(after["records"]),
        "after workload coverage",
    )
    records = []
    for k, current in new.items():
        baseline, reserved = old[k[:-1]], new[k[:-1] + ("reserved",)]
        hashes = {t["output_sha256"] for r in (baseline, current, reserved) for t in r["trials"]}
        require(len(hashes) == 1, f"output hash mismatch: {k}")
        for dataset, record in ((before, baseline), (after, current), (after, reserved)):
            require(len(record["trials"]) == dataset["config"]["repeats"], "trial count")
            for trial in record["trials"]:
                require(
                    trial["elapsed_s"] > 0
                    and abs(trial["throughput_tok_s"] - 128 / trial["elapsed_s"]) < 1e-6,
                    "timing/TPS",
                )
                require(
                    trial["prompt_tokens_per_request"]
                    == (256 if record["scenario"] == "pressure" else 513),
                    "prompt length",
                )
                counts = trial["counters"]
                require(counts["completed_requests"] == 4, "completion count")
                require(
                    counts["prefill_tokens"]
                    + counts["decode_tokens"]
                    + counts["saved_prefill_tokens"]
                    - counts["recomputed_tokens"]
                    - counts["recompute_cache_hit_tokens"]
                    == 4 * (trial["prompt_tokens_per_request"] + 31),
                    f"computed token accounting: {k}",
                )
                require(
                    counts["prefix_hit_tokens"] == counts["saved_prefill_tokens"], "hit metrics"
                )
                gauges = trial["final_gauges"]
                require(
                    gauges["kv_free_blocks"] + gauges["prefix_evictable_blocks"]
                    == record["blocks"],
                    f"KV page leak: {k}",
                )
                require(
                    all(
                        gauges[n] == 0
                        for n in ("kv_reserved_blocks", "worker_requests", "unfinished_requests")
                    ),
                    "live request leak",
                )
                for metric in ("ttft_ms", "latency_ms"):
                    require(
                        len(trial[metric]) == 4
                        and all(0 <= value <= trial["elapsed_s"] * 1000 for value in trial[metric]),
                        f"invalid {metric}",
                    )
                require(
                    all(a <= b for a, b in zip(trial["ttft_ms"], trial["latency_ms"])),
                    "TTFT exceeds completion latency",
                )
                require(
                    counts["preemptions"] >= counts["resumed_requests"] >= 0, "preemption counts"
                )
                if record["policy"] == "reserved":
                    require(
                        counts["preemptions"] == counts["recomputed_tokens"] == 0,
                        "reserved recompute",
                    )
            for reported, raw in (("median_throughput_tok_s", "throughput_tok_s"),):
                require(
                    abs(statistics.median(t[raw] for t in record["trials"]) - record[reported])
                    < 1e-9,
                    "incorrect median TPS",
                )
            require(
                abs(
                    statistics.median(statistics.median(t["ttft_ms"]) for t in record["trials"])
                    - record["median_ttft_ms"]
                )
                < 1e-9,
                "incorrect median TTFT",
            )

        def median(record, metric):
            return statistics.median(statistics.median(t[metric]) for t in record["trials"])

        def tail(record):
            return statistics.median(max(t["latency_ms"]) for t in record["trials"])

        records.append(
            {
                **{n: current[n] for n in ("mode", "blocks", "backend", "scenario", "policy")},
                "before_tok_s": baseline["median_throughput_tok_s"],
                "after_reserved_tok_s": reserved["median_throughput_tok_s"],
                "after_tok_s": current["median_throughput_tok_s"],
                "change_vs_baseline_percent": (
                    current["median_throughput_tok_s"] / baseline["median_throughput_tok_s"] - 1
                )
                * 100,
                "change_vs_reserved_percent": (
                    current["median_throughput_tok_s"] / reserved["median_throughput_tok_s"] - 1
                )
                * 100,
                "before_ttft_ms": baseline["median_ttft_ms"],
                "after_ttft_ms": current["median_ttft_ms"],
                "before_max_latency_ms": tail(baseline),
                "after_max_latency_ms": tail(current),
                "before_priority_ttft_ms": median(baseline, "priority_ttft_ms")
                if k[3] == "priority"
                else None,
                "after_priority_ttft_ms": median(current, "priority_ttft_ms")
                if k[3] == "priority"
                else None,
                "median_preemptions": statistics.median(
                    t["counters"]["preemptions"] for t in current["trials"]
                ),
                "median_recomputed_tokens": statistics.median(
                    t["counters"]["recomputed_tokens"] for t in current["trials"]
                ),
                "median_queue_wait_seconds": statistics.median(
                    t["counters"]["queue_wait_seconds"] for t in current["trials"]
                ),
                "output_sha256": next(iter(hashes)),
                "checks_passed": True,
            }
        )
    return {
        "baseline_revision": before["revision"],
        "before_source_sha256": before["source_sha256"],
        "after_source_sha256": after["source_sha256"],
        "benchmark_sha256": after["benchmark_sha256"],
        "all_checks_passed": True,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "out"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(Path(args.before).read_text()), json.loads(Path(args.after).read_text())
    )
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"validated {len(result['records'])} workloads: outputs, work and resources pass")


if __name__ == "__main__":
    main()
