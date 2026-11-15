"""Validate execution benchmark provenance, timing, output, work and resources."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(f"invalid execution comparison: {message}")


def key(record):
    return tuple(record[name] for name in ("mode", "prompt_length", "batch_size", "scenario"))


def index(dataset):
    config = dataset["config"]
    expected = {
        (mode, length, batch, scenario)
        for mode, length, batch in itertools.product(
            config["modes"], config["prompt_lengths"], config["batch_sizes"]
        )
        for scenario in (["single"] if batch == 1 else config["scenarios"])
    }
    records = {key(record): record for record in dataset["records"]}
    require(set(records) == expected and len(records) == len(dataset["records"]), "coverage")
    for workload, record in records.items():
        require(len(record["trials"]) == config["repeats"], "repeat count")
        hashes = set()
        for trial in (record["cold"], *record["trials"]):
            n, tokens = workload[2], config["output_tokens"]
            elapsed = trial["elapsed_s"]
            require(math.isfinite(elapsed) and elapsed > 0, "elapsed time")
            require(trial["generated_tokens"] == n * tokens, "output count")
            require(abs(trial["throughput_tok_s"] - n * tokens / elapsed) < 1e-8, "TPS")
            hashes.add(trial["output_sha256"])
            for metric in ("ttft_ms", "latency_ms", "tpot_ms"):
                require(len(trial[metric]) == n, f"{metric} count")
                require(
                    all(math.isfinite(v) and 0 <= v <= elapsed * 1000 for v in trial[metric]),
                    metric,
                )
            require(
                all(t <= end for t, end in zip(trial["ttft_ms"], trial["latency_ms"])),
                "TTFT ordering",
            )
            gaps = list(trial["inter_token_ms"].values())
            require(
                len(gaps) == n and all(len(gap) == tokens - 1 for gap in gaps), "token intervals"
            )
            require(
                all(math.isfinite(v) and v >= 0 for gap in gaps for v in gap), "interval timing"
            )
            counters = trial["counters"]
            require(counters["completed_requests"] == n, "completion count")
            require(counters["prefill_tokens"] == n * workload[1], "Prefill work")
            require(n * (tokens - 1) <= counters["decode_tokens"] <= n * tokens, "Decode work")
            gauges = trial["gauges"]
            require(
                all(
                    gauges[name] == 0
                    for name in (
                        "worker_requests",
                        "unfinished_requests",
                        "runtime_retained_results",
                        "kv_reserved_blocks",
                    )
                ),
                "live request leak",
            )
            require(
                gauges["kv_free_blocks"] + gauges["prefix_evictable_blocks"] == 64, "KV page leak"
            )
            require(trial["retained_results"] == n, "retained history")
            require(
                trial["peak_allocated_bytes"] >= trial["resident_allocated_bytes"] > 0,
                "memory accounting",
            )
        require(len(hashes) == 1, f"unstable outputs {workload}")
        for metric in ("throughput_tok_s", "ttft_ms", "tpot_ms", "latency_ms"):
            values = [
                statistics.median(t[metric]) if isinstance(t[metric], list) else t[metric]
                for t in record["trials"]
            ]
            require(abs(record[f"median_{metric}"] - statistics.median(values)) < 1e-8, "median")
        for capture in record["captures"]:
            require(capture["batch"] > 0 and capture["first_decode_graph_ms"] > 0, "capture timing")
    return records


def compare(before, after):
    for field in (
        "model",
        "python",
        "torch",
        "cuda",
        "hardware",
        "packages",
        "visible_devices",
        "benchmark_sha256",
    ):
        require(before[field] == after[field], f"different {field}")
    config = lambda dataset: {
        k: v for k, v in dataset["config"].items() if k not in {"out", "variant"}
    }
    require(config(before) == config(after), "different configuration")
    require(before["config"]["variant"] == "baseline", "baseline variant")
    require(after["config"]["variant"] == "all", "after variant")
    require(not before["working_tree_dirty"], "dirty baseline checkout")
    old, new = index(before), index(after)
    require(set(old) == set(new), "workload mismatch")
    records = []
    for workload, baseline in old.items():
        current = new[workload]
        require(
            baseline["trials"][0]["output_sha256"] == current["trials"][0]["output_sha256"],
            f"output mismatch {workload}",
        )
        for name in ("prefill_tokens", "decode_tokens", "graph_replays", "lookahead_steps"):
            require(
                [t["counters"][name] for t in baseline["trials"]]
                == [t["counters"][name] for t in current["trials"]],
                f"changed work {name}",
            )
        records.append(
            {
                **{
                    name: current[name]
                    for name in ("mode", "prompt_length", "batch_size", "scenario")
                },
                **{
                    f"{prefix}_{metric}": record[f"median_{metric}"]
                    for prefix, record in (("before", baseline), ("after", current))
                    for metric in ("throughput_tok_s", "ttft_ms", "tpot_ms", "latency_ms")
                },
                "change_percent": (
                    current["median_throughput_tok_s"] / baseline["median_throughput_tok_s"] - 1
                )
                * 100,
                "output_sha256": current["trials"][0]["output_sha256"],
            }
        )
    return {
        "baseline_revision": before["revision"],
        "after_revision": after["revision"],
        "before_source_sha256": before["source_sha256"],
        "after_source_sha256": after["source_sha256"],
        "benchmark_sha256": after["benchmark_sha256"],
        "all_checks_passed": True,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    result = compare(
        json.loads(Path(args.before).read_text()), json.loads(Path(args.after).read_text())
    )
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"validated {len(result['records'])} execution workloads")


if __name__ == "__main__":
    main()
