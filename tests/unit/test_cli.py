from mango.entrypoints.cli import build_parser


def test_cli_accepts_help_and_version_arguments() -> None:
    parser = build_parser()
    assert parser.prog == "mango"
    assert parser.parse_args([])


def test_cli_exposes_quantization_selection():
    from mango.entrypoints.cli import _engine_args

    args = build_parser().parse_args(["--model", "local", "--quantization", "fp8"])
    assert _engine_args(args).quantization == "fp8"
