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
