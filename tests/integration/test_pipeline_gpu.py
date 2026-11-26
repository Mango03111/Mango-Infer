"""Compare fused Qwen3 pipeline stages against a single GPU on the same input."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from mango.engine import Engine, EngineArgs


@pytest.mark.skipif(
    os.environ.get("MANGO_DISTRIBUTED_GPU_TESTS") != "1",
    reason="set MANGO_DISTRIBUTED_GPU_TESTS=1 with two free CUDA devices and MANGO_TEST_MODEL",
)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_pp2_fused_residual_and_request_lifecycle(tmp_path, dtype):
    checkpoint = os.environ.get("MANGO_TEST_MODEL", "")
    if not checkpoint or not Path(checkpoint).is_dir() or torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices and a local Qwen3 checkpoint are required")

    worker = [__file__, checkpoint, str(tmp_path), dtype]
    subprocess.run([sys.executable, *worker], check=True, timeout=120)
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc-per-node=2", *worker],
        check=True, timeout=120,
    )

    single, first, last = (
        torch.load(tmp_path / name, weights_only=True)
        for name in ("single.pt", "pp-0.pt", "pp-1.pt")
    )
    torch.testing.assert_close(first["boundary"], single["boundary"], rtol=0, atol=0)
    for stage in (first, last):
        for key in ("hidden", "logits"):
            error = (stage[key].float() - single[key].float()).abs().max().item()
            print(f"{dtype} {key} max abs error: {error:.6g}")
            torch.testing.assert_close(stage[key], single[key], rtol=0.01, atol=0.125)
        assert torch.equal(stage["logits"].argmax(-1), single["logits"].argmax(-1))
        assert stage["tokens"] == single["tokens"]
    torch.testing.assert_close(first["logits"], last["logits"], rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("MANGO_DISTRIBUTED_GPU_TESTS") != "1",
    reason="set MANGO_DISTRIBUTED_GPU_TESTS=1 with two free CUDA devices and MANGO_TEST_MODEL",
)
def test_pp2_compiled_prefill_with_decode_graph(tmp_path):
    checkpoint = os.environ.get("MANGO_TEST_MODEL", "")
    if not checkpoint or not Path(checkpoint).is_dir() or torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices and a local Qwen3 checkpoint are required")

    benchmark = Path(__file__).resolve().parents[2] / "benchmarks/end_to_end/distributed.py"
    results = {}
    for mode in ("graph", "compile-graph"):
        output = tmp_path / f"{mode}.json"
        subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
             str(benchmark), "--model", checkpoint, "--pipeline-parallel-size", "2",
             "--mode", mode, "--batch-size", "2", "--output-tokens", "8",
             "--warmup", "1", "--repeats", "2", "--out", str(output)],
            check=True, timeout=360,
        )
        results[mode] = json.loads(output.read_text())

    reference = results["graph"]["records"][0]["output_sha256"][0]
    for mode, run in results.items():
        for record in run["warmup"] + run["records"]:
            assert record["output_sha256"] == [reference, reference]
            assert record["generated_tokens"] == 16
            for rank in record["rank_results"]:
                assert rank["completed_requests"] == 2
                assert rank["failed_requests"] == rank["graph_eager_fallbacks"] == 0
                assert rank["compiled_prefills"] == int(mode == "compile-graph")
                assert rank["graph_replays"] == 7
        assert run["warmup"][0]["graph_captures"] == 2
        assert all(record["graph_captures"] == 0 for record in run["records"])


def run_worker(checkpoint: str, output_dir: Path, dtype: str) -> None:
    pp_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    engine = Engine.from_pretrained(EngineArgs(
        model=checkpoint, dtype=dtype, pipeline_parallel_size=pp_size,
        distributed_backend="nccl", attention_backend="flash", fast_ops=True,
        context_length=256, num_blocks=4, token_budget=128,
    ))
    try:
        runtime = engine.core.executor.runtime
        runtime.eos = set()
        model = runtime.model
        prompt = tuple((index * 17 + 11) % 32000 for index in range(128))
        measurements = {}
        hidden_states, step_logits = [], []
        logits = model.logits

        def record_logits(hidden):
            result = logits(hidden)
            hidden_states.append(hidden.detach().cpu())
            step_logits.append(result.detach().cpu())
            return result

        with patch.object(model, "logits", record_logits):
            if pp_size == 1:
                midpoint = (len(model.backbone.layers) + 1) // 2
                boundary_weight = model.backbone.layers[midpoint].input_layernorm.weight
                add_norm = model._add_norm

                def record_residual(x, residual, weight, eps):
                    output, summed = add_norm(x, residual, weight, eps)
                    if weight is boundary_weight and "boundary" not in measurements:
                        measurements["boundary"] = summed.detach().cpu()
                    return output, summed

                with patch.object(model, "_add_norm", record_residual):
                    request = finish_request(engine, prompt)
            elif rank == 0:
                send = model._pipeline.send_forward

                def record_send(hidden):
                    if "boundary" not in measurements:
                        measurements["boundary"] = hidden.detach().cpu()
                    send(hidden)

                with patch.object(model._pipeline, "send_forward", record_send):
                    request = finish_request(engine, prompt)
            else:
                request = finish_request(engine, prompt)

        measurements.update(
            tokens=engine.output(request).token_ids,
            hidden=torch.cat(hidden_states),
            logits=torch.cat(step_logits),
        )
        engine.release(request)
        assert_clean(engine)

        request = engine.submit_tokens(prompt, max_new_tokens=4)
        engine.step()
        assert engine.metrics["kv_free_blocks"] < 4
        assert engine.cancel(request).status.value == "cancelled"
        engine.release(request)
        assert_clean(engine)

        request = engine.submit_tokens(prompt, max_new_tokens=4)
        engine.step()
        assert engine.metrics["kv_free_blocks"] < 4
        # Inject after the collective on every rank to test cleanup without
        # leaving another rank inside a point-to-point operation.
        with (
            patch.object(runtime, "_sample", side_effect=RuntimeError("test decode failure")),
            pytest.raises(RuntimeError, match="test decode failure"),
        ):
            engine.step()
        assert engine.output(request).status.value == "failed"
        assert engine.output(request).error == "test decode failure"
        engine.release(request)
        assert_clean(engine)

        request = finish_request(engine, prompt)
        assert engine.output(request).token_ids == measurements["tokens"]
        engine.release(request)
        assert_clean(engine)
        assert engine.metrics["completed_requests"] == 2
        assert engine.metrics["cancelled_requests"] == engine.metrics["failed_requests"] == 1
        name = "single.pt" if pp_size == 1 else f"pp-{rank}.pt"
        torch.save(measurements, output_dir / name)
    finally:
        engine.close()


def finish_request(engine: Engine, prompt: tuple[int, ...]) -> str:
    request = engine.submit_tokens(prompt, max_new_tokens=4)
    engine.run()
    output = engine.output(request)
    assert output.status.value == "finished"
    assert len(output.token_ids) == 4
    return request


def assert_clean(engine: Engine) -> None:
    metrics = engine.metrics
    assert metrics["unfinished_requests"] == metrics["retained_results"] == 0
    assert metrics["kv_free_blocks"] == 4


if __name__ == "__main__":
    run_worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
