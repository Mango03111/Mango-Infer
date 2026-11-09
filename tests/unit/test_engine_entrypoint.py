from mango.entrypoints.cli import build_parser


def test_cli_parses_runtime_configuration():
    args = build_parser().parse_args(
        [
            "--model", "/tmp/model",
            "--device", "cuda:0",
            "--max-new-tokens", "8",
            "--temperature", "0.2",
            "--attention", "flash",
            "--cuda-graph",
            "--json",
        ]
    )
    assert args.model == "/tmp/model"
    assert args.max_new_tokens == 8
    assert args.temperature == 0.2
    assert args.attention == "flash"
    assert args.cuda_graph is True
    assert args.as_json is True
