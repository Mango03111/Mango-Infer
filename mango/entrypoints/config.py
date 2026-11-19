"""Load TOML launch parameters and expand environment references."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_SECTIONS = ("service", "runtime")


def _expand(value: Any, environ: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(3)
            fallback = match.group(2)
            return environ.get(name, fallback if fallback is not None else "")
        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_expand(item, environ) for item in value]
    return value


def load_config_defaults(
    path: str | Path, *, environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    config_path = Path(path).expanduser()
    environ = os.environ if environ is None else environ
    try:
        with config_path.open("rb") as stream:
            document = tomllib.load(stream)
        unknown_sections = set(document).difference(_SECTIONS)
        if unknown_sections:
            raise ValueError(f"unsupported config sections: {', '.join(sorted(unknown_sections))}")
        defaults = {}
        for section in _SECTIONS:
            values = document.get(section, {})
            if not isinstance(values, dict):
                raise TypeError(f"config section must be a table: {section}")
            for name, value in values.items():
                value = _expand(value, environ)
                if name in defaults and defaults[name] != value:
                    raise ValueError(f"config sections define different values for {name!r}")
                defaults[name] = value
        return defaults
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid config {config_path}: {exc}") from exc
