import json
import os
import statistics
import subprocess
from pathlib import Path

from benchmarks.end_to_end.compare_execution import index
from benchmarks.end_to_end.compare_sampling import compare

work = Path("/tmp/mango-stage10")
repo = Path("/home/antl/hyx/Mango-Infer")
sequence = [
    ("before", work / "baseline"),
    ("after", repo),
    ("after", repo),
    ("before", work / "baseline"),
]
data = []
for n, (version, cwd) in enumerate(sequence, 1):
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(cwd)
    )
    out = work / f"interleaved-{n}-{version}.json"
    command = [
        "/home/antl/hyx/env/mangoinfer/bin/python",
        str(work / "execution.py"),
        "--model",
        "/home/antl/llm_model/Qwen3-0.6B",
        "--variant",
        "all",
        "--modes",
        "flash",
        "fast",
        "graph",
        "compile",
        "combined",
        "--prompt-lengths",
        "128",
        "--batch-sizes",
        "4",
        "--scenarios",
        "batch",
        "--out",
        str(out),
    ]
    with (work / f"interleaved-{n}-{version}.log").open("w") as log:
        subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=log, check=True)
    d = json.loads(out.read_text())
    index(d)
    data.append(d)
    print("Completed", n, version, flush=True)
# Validate both pairings using full provenance/output/work/resource checks.
compare(data[0], data[1])
compare(data[3], data[2])
rows = []
for mode in data[0]["config"]["modes"]:
    trials = lambda ds, mode=mode: [
        t["throughput_tok_s"]
        for d in ds
        for r in d["records"]
        if r["mode"] == mode
        for t in r["trials"]
    ]
    before, after = trials([data[0], data[3]]), trials([data[1], data[2]])
    old, new = statistics.median(before), statistics.median(after)
    rows.append(
        {
            "mode": mode,
            "baseline_median_tok_s": old,
            "after_median_tok_s": new,
            "throughput_change_percent": (new / old - 1) * 100,
            "baseline_trials_tok_s": before,
            "after_trials_tok_s": after,
        }
    )
result = {
    "all_checks_passed": True,
    "sequence": ["before", "after", "after", "before"],
    "workload": {"prompt_tokens": 128, "batch": 4, "scenario": "batch", "output_tokens": 32},
    "timed_trials": 100,
    "baseline_revision": data[0]["revision"],
    "after_source_sha256": data[1]["source_sha256"],
    "records": rows,
}
(work / "interleaved-summary.json").write_text(json.dumps(result, indent=2) + "\n")
print([(r["mode"], round(r["throughput_change_percent"], 2)) for r in rows])
