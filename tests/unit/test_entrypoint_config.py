from pathlib import Path

import pytest

from mango.entrypoints.config import find_config, load_config_defaults


def test_config_defaults_expand_environment_and_flatten_tables(tmp_path, monkeypatch):
    path = tmp_path / "serve.toml"
    path.write_text(
        """
        [service]
        model = "${MODEL_DIR:-/models/default}"
        port = 8123
        [runtime]
        attention = "$ATTENTION"
        fast_ops = true
        """,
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


def test_find_config_supports_separate_and_inline_values(tmp_path):
    path = Path("~/serve.toml")
    assert find_config(["--config", str(path)]) == path.expanduser()
    assert find_config([f"--config={path}"]) == path.expanduser()
    assert find_config([]) is None


def test_config_rejects_unknown_sections_and_keys(tmp_path):
    section = tmp_path / "section.toml"
    section.write_text("[logging]\nlevel = 'INFO'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported config sections"):
        load_config_defaults(section)

    key = tmp_path / "key.toml"
    key.write_text("[service]\nporrt = 8003\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported config keys"):
        load_config_defaults(key)
