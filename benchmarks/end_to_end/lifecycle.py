"""Check request counters, retained history and KV reclamation over repeated runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from benchmarks.end_to_end.engine import MODES, positive, synchronize
from mango.engine import Engine, EngineArgs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=list(MODES), default="eager")
    parser.add_argument("--requests", type=positive, default=100)
    parser.add_argument("--history-limit", type=positive, default=4)
    parser.add_argument("--output-tokens", type=positive, default=3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    engine = Engine.from_pretrained(EngineArgs(
        model=args.model, device=args.device, context_length=512, num_blocks=8,
        max_batch_size=2, max_completed_requests=args.history_limit, **MODES[args.mode],
    ))
    engine.core.executor.runtime.eos = set()
    snapshots = []
    digests = set()
    synchronize(args.device)
    start = time.perf_counter()
    try:
        for index in range(args.requests):
            request_id = engine.submit_tokens((1, 2, 3), max_new_tokens=args.output_tokens)
            engine.wait(request_id)
            output = engine.output(request_id)
            digests.add(hashlib.sha256(json.dumps(output.token_ids).encode()).hexdigest())
            runtime = engine.core.executor.runtime
            metrics = engine.metrics
            if not (
                len(output.token_ids) == args.output_tokens
                and metrics["completed_requests"] == index + 1
                and metrics["unfinished_requests"] == 0
                and metrics["worker_requests"] == 0
                and metrics["runtime_retained_results"] == 0
                and metrics["retained_results"] <= args.history_limit
                and metrics["kv_free_blocks"] == 8
                and metrics["kv_reserved_blocks"] == 0
                and runtime._pending is None
            ):
                raise RuntimeError(f"lifecycle invariant failed after request {index + 1}")
            if (index + 1) % 10 == 0 or index + 1 == args.requests:
                snapshots.append({
                    "requests_run": index + 1,
                    "metrics": metrics,
                    "runtime_requests": len(runtime.requests),
                    "scheduler_requests": len(engine.scheduler),
                    "kv_free_blocks": runtime.pool.manager.free_blocks,
                    "reserved_blocks": runtime._reserved,
                    "gpu_allocated_mib": torch.cuda.memory_allocated(args.device) / 2**20
                    if torch.device(args.device).type == "cuda" else None,
                })
        if len(digests) != 1:
            raise RuntimeError("greedy output changed between repeated identical requests")
        synchronize(args.device)
        result = {
            "config": vars(args),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hardware": torch.cuda.get_device_name(args.device)
            if torch.device(args.device).type == "cuda" else "CPU",
            "torch": torch.__version__,
            "elapsed_s": time.perf_counter() - start,
            "output_sha256": next(iter(digests)),
            "snapshots": snapshots,
        }
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(snapshots[-1], indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
