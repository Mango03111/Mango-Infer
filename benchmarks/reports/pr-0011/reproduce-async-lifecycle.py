import asyncio
import hashlib
import json
from pathlib import Path

import torch

from benchmarks.end_to_end.execution import source_hash
from mango.engine import AsyncEngine, EngineArgs, SamplingParams


async def main():
    args = EngineArgs(
        model="/home/antl/llm_model/Qwen3-0.6B",
        device="cuda:0",
        context_length=512,
        num_blocks=8,
        token_budget=128,
        max_batch_size=4,
        max_completed_requests=4,
        attention_backend="flash",
        fast_ops=True,
        cuda_graph=True,
        async_decode=True,
    )
    snapshots = []
    hashes = {}
    async with AsyncEngine.from_pretrained(args) as engine:
        for index in range(100):
            policy = "filtered" if index % 2 else "greedy"
            params = SamplingParams(
                16,
                temperature=0.8 if policy == "filtered" else 0,
                top_k=20 if policy == "filtered" else 0,
                top_p=0.9,
                min_p=0.05,
                seed=17,
                ignore_eos=True,
            )
            output = await engine.generate("请解释 KV Cache。", sampling_params=params)
            assert output.status == "finished" and len(output.token_ids) == 16
            sha = hashlib.sha256(json.dumps(output.token_ids).encode()).hexdigest()
            if policy in hashes:
                assert hashes[policy] == sha
            hashes[policy] = sha
            metrics = await engine.metrics()
            assert (
                metrics["unfinished_requests"]
                == metrics["worker_requests"]
                == metrics["kv_reserved_blocks"]
                == 0
            )
            assert metrics["kv_free_blocks"] == 8 and metrics["retained_results"] <= 4
            assert not engine._streams
            if (index + 1) % 10 == 0:
                snapshots.append(
                    {
                        "requests": index + 1,
                        "retained_results": metrics["retained_results"],
                        "free_blocks": metrics["kv_free_blocks"],
                        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                    }
                )
    assert (
        max(s["allocated_mib"] for s in snapshots) - min(s["allocated_mib"] for s in snapshots) < 1
    )
    result = {
        "all_checks_passed": True,
        "requests": 100,
        "policy_counts": {"greedy": 50, "filtered": 50},
        "output_tokens": 16,
        "source_sha256": source_hash(),
        "output_hashes": hashes,
        "snapshots": snapshots,
        "final_metrics": metrics,
    }
    Path("/tmp/mango-stage10/async-lifecycle.json").write_text(json.dumps(result, indent=2) + "\n")
    print("100 asynchronous requests with alternating sampling policies passed")


asyncio.run(main())
