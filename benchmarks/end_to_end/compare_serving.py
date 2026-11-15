"""Validate source/workload provenance and summarize serial HTTP measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from benchmarks.end_to_end.serving import source_hash

ENVIRONMENT_KEYS = (
    "model", "python", "torch", "cuda", "hardware", "visible_devices", "packages",
    "benchmark_sha256", "runtime", "transport", "repeats", "warmup",
)
MEASUREMENTS = (
    "elapsed_s", "throughput_tok_s", "ttft_ms", "first_text_ms", "body_bytes", "frames",
    "client_cpu_ms", "server_cpu_ms", "decode_ms", "decode_calls",
)


def summarize(baselines, candidates, *, baseline_hash, candidate_hash, benchmark_hash):
    runs = [*baselines, *candidates]
    if not baselines or not candidates:
        raise ValueError("both baseline and candidate runs are required")
    environment = {key: baselines[0][key] for key in ENVIRONMENT_KEYS}
    if environment["benchmark_sha256"] != benchmark_hash:
        raise ValueError("benchmark differs from the measured harness")
    for run in runs:
        if {key: run[key] for key in ENVIRONMENT_KEYS} != environment:
            raise ValueError("environment, workload options or benchmark changed")
        if run["external_traffic_detected"]:
            raise ValueError("external GPU requests overlapped")
        if not run["correctness_checks"]["disconnect_cancelled"]:
            raise ValueError("disconnect check failed")
    for run in baselines:
        if run["working_tree_dirty"] or run["source_sha256"] != baseline_hash:
            raise ValueError("baseline source is dirty or mismatched")
    for run in candidates:
        if run["source_sha256"] != candidate_hash:
            raise ValueError("candidate source differs from measured source")
    groups = defaultdict(list)
    references = {}
    case_sets = []
    for runs_for_version in (baselines, candidates):
        version_shapes = None
        for run in runs_for_version:
            shape_cases = defaultdict(set)
            counts = defaultdict(int)
            for row in run["records"]:
                shape = (row["prompt_tokens"], row["output_tokens"])
                shape_cases[shape].add(row["case"])
                counts[(*shape, row["case"])] += 1
                hashes = (row["token_sha256"], row["text_sha256"])
                if references.setdefault(shape, hashes) != hashes:
                    raise ValueError("token/text output differs between runs or cases")
                if row["terminal_events"] != 1 or row["kv_free_blocks"] != 32:
                    raise ValueError("terminal or resource check failed")
                if row["decode_calls"] != row["output_tokens"]:
                    raise ValueError("unexpected decode coverage")
                if not 0 <= row["trial"] < run["repeats"]:
                    raise ValueError("warmup included in steady samples")
                groups[(*shape, row["case"])].append(row)
            if not counts or any(n != run["repeats"] for n in counts.values()):
                raise ValueError("missing timed samples")
            if version_shapes is None:
                version_shapes = dict(shape_cases)
            elif dict(shape_cases) != version_shapes:
                raise ValueError("shape/case coverage changed between repeated runs")
        case_sets.append(version_shapes)
    if set(case_sets[0]) != set(case_sets[1]):
        raise ValueError("baseline and candidate workloads differ")
    for cases in case_sets[0].values():
        if cases != {"baseline"}:
            raise ValueError("baseline must use the previous default protocol")
    for cases in case_sets[1].values():
        if cases != {"delta:1", "delta:4", "delta:8", "legacy:1"}:
            raise ValueError("candidate comparison requires delta:1/4/8 and legacy:1")
    rows = []
    for (prompt_tokens, output_tokens, case), samples in sorted(groups.items()):
        row = {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "case": case,
               "samples": len(samples)}
        for key in MEASUREMENTS:
            values = [sample[key] for sample in samples if sample[key] is not None]
            row[key] = statistics.median(values) if values else None
        row["elapsed_range_s"] = [min(s["elapsed_s"] for s in samples),
                                  max(s["elapsed_s"] for s in samples)]
        row["decode_share_percent"] = row["decode_ms"] / (row["elapsed_s"] * 10)
        before = groups[(prompt_tokens, output_tokens, "baseline")]
        for key in ("throughput_tok_s", "body_bytes", "frames", "client_cpu_ms", "server_cpu_ms"):
            baseline = statistics.median(s[key] for s in before)
            row[key + "_change_percent"] = 100 * (row[key] / baseline - 1)
        rows.append(row)
    return {
        "environment": environment,
        "baseline_source_sha256": baseline_hash, "candidate_source_sha256": candidate_hash,
        "baseline_revisions": sorted({r["revision"] for r in baselines}),
        "candidate_measured_revisions": sorted({r["revision"] for r in candidates}),
        "candidate_working_tree_dirty": [r["working_tree_dirty"] for r in candidates],
        "all_output_hashes_match": True, "external_traffic_detected": False,
        "timed_requests": sum(len(r["records"]) for r in runs), "rows": rows,
        "notes": ["Medians of steady requests; no warmup/cold samples included.",
                  "Single GPU, serial clients; results do not establish concurrent capacity.",
                  "Body bytes exclude HTTP framing. CPU includes benchmark profiling overhead.",
                  "Coalescing changes writes, not model steps or full-prefix decode calls."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--candidate", nargs="+", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--candidate-root", default=".")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = summarize(
        [json.loads(Path(p).read_text()) for p in args.baseline],
        [json.loads(Path(p).read_text()) for p in args.candidate],
        baseline_hash=source_hash(Path(args.baseline_root)),
        candidate_hash=source_hash(Path(args.candidate_root)),
        benchmark_hash=hashlib.sha256(Path(__file__).with_name("serving.py").read_bytes()).hexdigest(),
    )
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
