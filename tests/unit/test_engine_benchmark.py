from argparse import Namespace

from benchmarks.end_to_end.engine import build_args, token_ids


def test_benchmark_prompt_ids_are_deterministic():
    assert token_ids(4) == (11, 28, 45, 62)
    assert token_ids(4) == token_ids(4)


def test_benchmark_builds_graph_runtime_configuration():
    args = Namespace(
        model="/tmp/model",
        device="cuda:0",
        dtype="float16",
        max_batch_size=4,
        context_length=2048,
        block_size=256,
        num_blocks=32,
        token_budget=512,
    )
    config = build_args(args, "graph")
    assert config.max_batch_size == 4
    assert config.attention_backend == "flash"
    assert config.cuda_graph is True
    assert config.fast_ops is True


def test_all_benchmark_modes_match_runtime_modes():
    from benchmarks.end_to_end.engine import MODES
    from benchmarks.end_to_end.runtime import MODES as RUNTIME_MODES

    args = Namespace(
        model="/tmp/model", device="cuda:0", dtype="float16", max_batch_size=4,
        context_length=2048, block_size=256, num_blocks=32, token_budget=512,
    )
    for mode in MODES:
        config = build_args(args, mode)
        expected = RUNTIME_MODES["native-sdpa" if mode == "eager" else f"native-{mode}"]
        for name, value in expected.items():
            assert getattr(config, name) == value


def test_staggered_benchmark_admits_requests_during_execution(tiny_dense_runner):
    from benchmarks.end_to_end.engine import run_trial
    from mango.compute.runtime import RuntimeConfig
    from mango.engine import Engine, EngineArgs, EngineCore, SingleGPUWorker

    worker = SingleGPUWorker.from_runner(tiny_dense_runner, RuntimeConfig(
        context_length=64, block_size=2, num_blocks=32, max_batch_size=2, token_budget=4,
    ))
    worker.runtime.eos = set()
    engine = Engine(EngineArgs(model="tiny", device="cpu"), core=EngineCore(worker))
    try:
        records = [run_trial(
            engine, prompt_length=3, batch_size=2, output_tokens=4,
            scenario="staggered", arrival_interval_steps=2,
        ) for _ in range(2)]
        for record in records:
            assert [r["control_step"] for r in record["arrivals"]] == [0, 2]
            assert record["completed_requests"] == record["submitted_requests"] == 2
            assert record["prefill_tokens"] == 6
            assert record["decode_tokens"] == 6
            assert record["generated_tokens"] == 8
            assert record["final_gauges"]["kv_free_blocks"] == 32
            assert record["final_gauges"]["worker_requests"] == 0
            assert len(record["ttft_ms"]) == 2
        assert worker.runtime.stats["max_active"] == 2
        assert records[0]["output_sha256"] == records[1]["output_sha256"]
        assert engine.metrics["retained_results"] == 0
    finally:
        engine.close()


def test_benchmark_parser_rejects_invalid_workloads():
    import pytest

    from benchmarks.end_to_end.engine import build_parser

    for option in ("--repeats", "--output-tokens", "--batch-sizes", "--arrival-interval-steps"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--model", "tiny", "--out", "out.json", option, "0"])
