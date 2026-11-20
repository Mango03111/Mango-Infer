from pathlib import Path

import pytest

from mango.entrypoints.cli import _engine_args, build_parser
from mango.entrypoints.config import load_config_defaults
from mango.entrypoints.service import build_service_parser


def test_config_defaults_expand_environment_and_flatten_tables(tmp_path, monkeypatch):
    path = tmp_path / "serve.toml"
    path.write_text(
        '''
        [service]
        model = "${MODEL_DIR:-/models/default}"
        port = 8123
        [runtime]
        attention = "$ATTENTION"
        fast_ops = true
        ''',
        encoding="utf-8",
    )
    monkeypatch.setenv("MODEL_DIR", "/models/test")
    monkeypatch.setenv("ATTENTION", "flash")

    assert load_config_defaults(path) == {
        "model": "/models/test",
        "port": 8123,
        "attention": "flash",
        "fast_ops": True,
    }


def test_config_rejects_unknown_sections_and_keys(tmp_path, capsys):
    path = tmp_path / "serve.toml"
    path.write_text("[logging]\nlevel = 'INFO'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported config sections"):
        load_config_defaults(path)

    path.write_text("[service]\nporrt = 8003\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        build_service_parser().parse_args(["--config", str(path)])
    assert "unsupported config keys: porrt" in capsys.readouterr().err


def test_engine_configuration_equivalent_across_sources(tmp_path):
    path = tmp_path / "launch.toml"
    path.write_text('''
        [runtime]
        model = "test"
        max_model_len = 4096
        max_num_seqs = 3
        max_num_batched_tokens = 1024
        enable_prefix_caching = true
        num_blocks = "auto"
        compile_prefill = true
    ''')
    argv = ["--model", "test", "--context-length", "4096", "--max-batch-size", "3",
            "--token-budget", "1024", "--prefix-backend", "hash", "--num-blocks", "auto",
            "--compile-prefill"]
    env = {"MANGO_MODEL": "test", "MANGO_MAX_MODEL_LEN": "4096", "MANGO_MAX_NUM_SEQS": "3",
           "MANGO_MAX_NUM_BATCHED_TOKENS": "1024", "MANGO_ENABLE_PREFIX_CACHING": "on",
           "MANGO_NUM_BLOCKS": "auto", "MANGO_COMPILE_PREFILL": "true"}
    args, _ = build_parser().resolve(argv, environ={})
    settings = _engine_args(args)
    for parser, flags, variables in [
        (build_parser(), [f"--config={path}"], {}),
        (build_service_parser(), [], env),
        (build_service_parser(), ["--model", "test", "--max-model-len", "4096",
                                  "--max-num-seqs", "3", "--max-num-batched-tokens", "1024",
                                  "--enable-prefix-caching", "--num-blocks", "auto",
                                  "--compile-prefill"], {}),
    ]:
        resolved, _ = parser.resolve(flags, environ=variables)
        assert _engine_args(resolved) == settings
    assert settings.prefix_backend == "hash" and settings.compile_prefill


def test_precedence_applies_after_alias_normalization(tmp_path):
    path = tmp_path / "launch.toml"
    path.write_text('''
        [runtime]
        model = "from-toml"
        context_length = "${CONTEXT:-2048}"
        max_num_seqs = 2
        cuda_graph = true
        [service]
        api_keys = ["from-toml"]
    ''')
    args, sources = build_service_parser().resolve(
        ["--config", str(path), "--max-num-seqs=4", "--no-cuda-graph",
         "--api-key", "first", "--api-key", "second"],
        environ={"MANGO_MODEL": "from-env", "MANGO_MAX_MODEL_LEN": "1234", "CONTEXT": "512",
                 "MANGO_TOKEN_BUDGET": "128"},
    )
    assert (args.model, args.context_length, args.max_batch_size, args.token_budget) == (
        "from-toml", 512, 4, 128,
    )
    assert args.api_keys == ["first", "second"] and args.cuda_graph is False
    assert [sources[name] for name in ("context_length", "max_batch_size", "token_budget",
                                       "attention")] == ["config", "cli", "environment", "default"]


@pytest.mark.parametrize("argv", [
    ["--max-num-seqs=2", "--max-batch-size=3"],
    ["--prefix-backend=none", "--enable-prefix-caching"],
    ["--no-enable-prefix-caching", "--prefix-backend=radix"],
])
def test_cli_rejects_conflicting_aliases(argv, capsys):
    with pytest.raises(SystemExit) as failure:
        build_parser().resolve(argv, environ={})
    assert failure.value.code == 2
    assert "conflicting values" in capsys.readouterr().err


def test_toml_conflict_is_reported(tmp_path, capsys):
    path = tmp_path / "conflict.toml"
    path.write_text("[runtime]\nmax_model_len = 64\ncontext_length = 128\n")
    with pytest.raises(SystemExit):
        build_service_parser().parse_args(["--config", str(path)])
    assert "conflicting config values" in capsys.readouterr().err


@pytest.mark.parametrize("argv, environ, option", [
    ([], {"MANGO_KV_CACHE_DTYPE": "fp8"}, "--kv-cache-dtype"),
    (["--limit-mm-per-prompt.image", "1"], {}, "--limit-mm-per-prompt"),
])
def test_recognized_unavailable_options_fail_early(argv, environ, option, capsys):
    with pytest.raises(SystemExit) as failure:
        build_service_parser().resolve(argv, environ=environ)
    assert failure.value.code == 2
    assert f"{option} is not implemented" in capsys.readouterr().err


def test_distributed_options_are_exposed_and_mapped():
    from mango.entrypoints.cli import _engine_args, build_parser

    options = build_parser().parse_args([
        "--model", "local", "--tensor-parallel-size", "2",
        "--pipeline-parallel-size", "2", "--data-parallel-size", "1",
        "--distributed-backend", "gloo", "--master-addr", "127.0.0.1",
        "--master-port", "29599",
    ])
    args = _engine_args(options)
    assert (args.tensor_parallel_size, args.pipeline_parallel_size, args.data_parallel_size) == (2, 2, 1)
    assert args.distributed_backend == "gloo"
    assert (args.master_addr, args.master_port) == ("127.0.0.1", 29599)


@pytest.mark.parametrize("parameter", ['dtype = "fp8"', 'cuda_graph = 1', 'num_blocks = true'])
def test_toml_cannot_bypass_argument_types_or_choices(tmp_path, parameter, capsys):
    path = Path(tmp_path) / "invalid.toml"
    path.write_text(f"[runtime]\n{parameter}\n")
    with pytest.raises(SystemExit):
        build_service_parser().parse_args(["--config", str(path)])
    assert "invalid config parameter" in capsys.readouterr().err
