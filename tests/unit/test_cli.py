from mango.entrypoints.cli import build_parser


def test_cli_accepts_help_and_version_arguments() -> None:
    parser = build_parser()
    assert parser.prog == "mango"
    assert parser.parse_args([])
