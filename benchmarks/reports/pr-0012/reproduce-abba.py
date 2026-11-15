import os
import subprocess
import sys
from pathlib import Path

root = Path("/home/antl/hyx/Mango-Infer")
work = Path("/tmp/mango-stage101")
harness = root / "benchmarks/end_to_end/serving.py"
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(root))
for name, repo, cases in (
    ("before-a", work / "baseline", ["baseline"]),
    ("after-a", root, ["delta:1", "delta:4", "delta:8", "legacy:1"]),
    ("after-b", root, ["legacy:1", "delta:8", "delta:4", "delta:1"]),
    ("before-b", work / "baseline", ["baseline"]),
):
    print("START", name, flush=True)
    command = [
        sys.executable,
        str(harness),
        "--repo",
        str(repo),
        "--model",
        "/home/antl/llm_model/Qwen3-0.6B",
        "--cases",
        *cases,
        "--repeats",
        "5",
        "--warmup",
        "1",
        "--out",
        str(work / (name + ".json")),
    ]
    with (work / (name + ".progress.log")).open("w") as log:
        subprocess.run(command, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("DONE", name, flush=True)
