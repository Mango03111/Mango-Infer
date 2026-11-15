"""Check unchanged greedy execution and measured sampling/interface overhead."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from benchmarks.end_to_end.compare_execution import index, key, require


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
        "variant_flags",
    ):
        require(before[field] == after[field], f"different {field}")
    require(all(before["variant_flags"].values()), "baseline execution optimizations disabled")
    require(before["config"]["variant"] == after["config"]["variant"] == "all", "variant")
    require(not before["working_tree_dirty"], "dirty baseline")
    config = lambda d: {k: v for k, v in d["config"].items() if k != "out"}
    require(config(before) == config(after), "different workload configuration")
    old, new = index(before), index(after)
    rows = []
    for workload, baseline in old.items():
        current = new[workload]
        require(
            baseline["trials"][0]["output_sha256"] == current["trials"][0]["output_sha256"],
            f"output mismatch {workload}",
        )
        for field in ("prefill_tokens", "decode_tokens", "graph_replays", "lookahead_steps"):
            require(
                [t["counters"][field] for t in baseline["trials"]]
                == [t["counters"][field] for t in current["trials"]],
                f"work {field}",
            )
        rows.append(
            {
                **dict(zip(("mode", "prompt_length", "batch_size", "scenario"), key(current))),
                "before_tok_s": baseline["median_throughput_tok_s"],
                "after_tok_s": current["median_throughput_tok_s"],
                "throughput_change_percent": (
                    current["median_throughput_tok_s"] / baseline["median_throughput_tok_s"] - 1
                )
                * 100,
            }
        )
    return {
        "all_checks_passed": True,
        "baseline_revision": before["revision"],
        "after_source_sha256": after["source_sha256"],
        "benchmark_sha256": after["benchmark_sha256"],
        "records": rows,
    }


def check_interfaces(data):
    cfg = data["config"]
    expected = set(itertools.product(cfg["modes"], cfg["interfaces"], ["greedy", "filtered"]))
    rows = {(r["mode"], r["interface"], r["policy"]): r for r in data["records"]}
    require(set(rows) == expected and len(rows) == len(data["records"]), "interface coverage")
    for (mode, interface, policy), row in rows.items():
        require(len(row["trials"]) == cfg["repeats"], "interface repeats")
        hashes, texts = set(), set()
        for t in (row["cold"], *row["trials"]):
            require(math.isfinite(t["elapsed_s"]) and t["elapsed_s"] > 0, "interface timing")
            require(t["generated_tokens"] == cfg["output_tokens"], "interface output length")
            require(
                abs(t["throughput_tok_s"] - t["generated_tokens"] / t["elapsed_s"]) < 1e-8,
                "interface TPS",
            )
            if interface != "offline":
                require(
                    t["ttft_ms"] is not None and 0 <= t["ttft_ms"] <= t["elapsed_s"] * 1000,
                    "interface TTFT",
                )
            require(
                all(
                    t["metrics"][k] == 0
                    for k in (
                        "worker_requests",
                        "unfinished_requests",
                        "kv_reserved_blocks",
                        "runtime_retained_results",
                    )
                ),
                "interface live leak",
            )
            require(t["metrics"]["kv_free_blocks"] == 64, "interface KV leak")
            require(t["metrics"]["retained_results"] <= 4, "interface history")
            hashes.add(t["output_sha256"])
            texts.add(t["text_sha256"])
        require(len(hashes) == len(texts) == 1, "unstable interface output")
        offline = rows[(mode, "offline", policy)]
        require(next(iter(hashes)) == offline["trials"][0]["output_sha256"], "interface token hash")
        require(next(iter(texts)) == offline["trials"][0]["text_sha256"], "interface text hash")
        for field, values in (
            ("median_elapsed_ms", [t["elapsed_s"] * 1000 for t in row["trials"]]),
            ("median_throughput_tok_s", [t["throughput_tok_s"] for t in row["trials"]]),
        ):
            require(abs(row[field] - statistics.median(values)) < 1e-8, "interface median")
        overhead = (row["median_elapsed_ms"] / offline["median_elapsed_ms"] - 1) * 100
        require(
            abs(overhead - row["latency_overhead_vs_offline_percent"]) < 1e-8, "interface overhead"
        )
    return {
        "all_checks_passed": True,
        "groups": len(rows),
        "source_sha256": data["source_sha256"],
        "timed_trials": len(rows) * cfg["repeats"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--interfaces", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    load = lambda p: json.loads(Path(p).read_text())
    result = compare(load(args.before), load(args.after))
    interfaces = load(args.interfaces)
    require(result["after_source_sha256"] == interfaces["source_sha256"], "source fingerprint")
    result["interfaces"] = check_interfaces(interfaces)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Validated {len(result['records'])} greedy workloads and "
        f"{result['interfaces']['groups']} interface groups"
    )


if __name__ == "__main__":
    main()
