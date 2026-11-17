"""TOML defaults and environment expansion for service entry points."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")
_SECTIONS = {"service", "runtime"}
_CONFIG_KEYS = {
    "model", "device", "dtype", "prompt", "max_new_tokens", "temperature",
    "top_k", "top_p", "min_p", "ignore_eos", "seed", "stream", "stream_format",
    "stream_interval", "max_batch_size", "context_length", "block_size", "num_blocks",
    "token_budget", "max_completed_requests", "gpu_memory_utilization", "memory_reserve_mb",
    "kv_policy", "capacity_action", "max_wait_seconds", "request_timeout_seconds",
    "prefix_backend", "attention", "fast_ops", "gpu_metadata", "fused_norm_rope",
    "fused_add_norm", "cuda_graph", "compile_prefill", "async_decode", "as_json", "host",
    "port", "max_requests", "stream_buffer_size", "pid_file", "log_level", "log_format",
    "online_stats_interval", "disable_online_stats", "warmup_prompt", "warmup_tokens",
    "root_path", "max_body_bytes", "api_keys", "cors_origins", "http_timeout_seconds",
    "shutdown_timeout_seconds", "disable_access_log",
}


def find_config(argv: list[str]) -> Path | None:
    for index, value in enumerate(argv):
        if value == "--config" and index + 1 < len(argv):
            return Path(argv[index + 1]).expanduser()
        if value.startswith("--config="):
            return Path(value.split("=", 1)[1]).expanduser()
    return None


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(3)
            fallback = match.group(2)
            return os.environ.get(name, fallback if fallback is not None else "")
        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def load_config_defaults(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser()
    with config_path.open("rb") as stream:
        document = _expand(tomllib.load(stream))
    unknown_sections = set(document) - _SECTIONS
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        raise ValueError(f"unsupported config sections: {names}")
    defaults: dict[str, Any] = {}
    for section in _SECTIONS:
        values = document.get(section, {})
        if not isinstance(values, dict):
            raise TypeError(f"config section must be a table: {section}")
        defaults.update(values)
    unknown_keys = set(defaults) - _CONFIG_KEYS
    if unknown_keys:
        names = ", ".join(sorted(unknown_keys))
        raise ValueError(f"unsupported config keys: {names}")
    return defaults
