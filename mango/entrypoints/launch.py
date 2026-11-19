"""Resolve launch arguments before constructing the engine."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from dataclasses import asdict
from math import isfinite
from typing import Any

from mango.entrypoints.config import load_config_defaults

# These names provide early diagnostics for familiar options whose backends
# are still pending. Register the actual argument when its backend lands.
_UNAVAILABLE = {
    "tensor_parallel_size": "tensor parallelism",
    "pipeline_parallel_size": "pipeline parallelism",
    "data_parallel_size": "data parallelism",
    "kv_cache_dtype": "configurable KV cache dtype",
    "quantization": "quantization",
    "speculative_config": "speculative decoding",
    "tool_call_parser": "tool calling",
    "reasoning_parser": "selectable reasoning parsers",
    "enable_auto_tool_choice": "automatic tool choice",
    "limit_mm_per_prompt": "multimodal inputs",
    "mm_processor_kwargs": "multimodal inputs",
    "performance_mode": "performance presets",
    "optimization_level": "optimization presets",
    "enable_chunked_prefill": "a switch for chunked prefill (use --token-budget to tune it)",
    "max_cudagraph_capture_size": "a configurable CUDA Graph capture size",
    "trust_remote_code": "a switch for the model loader's remote-code policy",
    "served_model_name": "a startup override for the served model name",
}
_SWITCHES = {"enable_auto_tool_choice", "enable_chunked_prefill", "trust_remote_code"}


def parse_bool(value: Any) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off"}:
            return False
    raise ValueError("expected a boolean")


def parse_num_blocks(value: str) -> int | None:
    return None if value.strip().lower() == "auto" else int(value)


class _AliasAction(argparse.Action):
    """Store one spelling per flag so conflicting aliases can be detected."""

    def __call__(self, parser, namespace, values, option_string=None):
        options = vars(namespace).setdefault("_explicit_aliases", {})
        if self.nargs == 0:
            values = self.const
        previous = options.setdefault(self.dest, {})
        previous[option_string] = values
        if any(value != values for value in previous.values()):
            parser.error(f"conflicting values for {' and '.join(previous)}")
        setattr(namespace, self.dest, values)


class LaunchParser(argparse.ArgumentParser):
    """Use argparse's definitions for CLI, TOML and environment values."""

    def __init__(self, **kwargs):
        self.launch_defaults = {}
        self.launch_actions = {}
        super().__init__(allow_abbrev=False, **kwargs)
        self.add_argument("--config", launch=False, help="optional TOML launch configuration")

    def add_argument(self, *args, launch=True, **kwargs):
        default = kwargs.pop("default", None)
        action = super().add_argument(*args, default=argparse.SUPPRESS, **kwargs)
        if launch and kwargs.get("action") not in {"help", "version"}:
            self.launch_defaults.setdefault(action.dest, default)
            self.launch_actions.setdefault(action.dest, action)
        return action

    def add_runtime_alias(self, name, alias, **kwargs):
        self.add_argument(f"--{name}", action=_AliasAction, **kwargs)
        canonical = name.replace("-", "_")
        self.add_argument(f"--{alias}", dest=canonical, action=_AliasAction,
                          type=kwargs["type"], help=f"alias for --{name}")
        self.launch_actions[alias.replace("-", "_")] = self.launch_actions[canonical]

    def add_prefix_caching_alias(self):
        self.add_argument(
            "--prefix-backend", choices=("none", "hash", "radix"), default="none",
            action=_AliasAction,
        )
        self.add_argument(
            "--enable-prefix-caching", dest="prefix_backend", action=_AliasAction, nargs=0,
            const="hash", help="enable the hash prefix cache",
        )
        self.add_argument(
            "--no-enable-prefix-caching", dest="prefix_backend", action=_AliasAction, nargs=0,
            const="none", help="disable prefix caching",
        )
        self.launch_actions["enable_prefix_caching"] = self.launch_actions["prefix_backend"]

    def parse_args(self, args=None, namespace=None):
        return self.resolve(args, namespace=namespace)[0]

    def resolve(
        self, argv=None, *, namespace=None, environ: Mapping[str, str] | None = None
    ) -> tuple[argparse.Namespace, dict[str, str]]:
        args = super().parse_args(argv, namespace)
        cli = vars(args).copy()
        cli.pop("_explicit_aliases", None)
        config_path = cli.pop("config", None)
        environ = os.environ if environ is None else environ
        actions = self.launch_actions
        try:
            config = (
                load_config_defaults(config_path, environ=environ) if config_path is not None else {}
            )
            environment = {
                name: environ[f"MANGO_{name.upper()}"]
                for name in (*actions, *_UNAVAILABLE) if f"MANGO_{name.upper()}" in environ
            }
            values = self.launch_defaults.copy()
            sources = dict.fromkeys(values, "default")
            for source, layer in (("environment", environment), ("config", config), ("cli", cli)):
                for name in layer:
                    if name in _UNAVAILABLE:
                        self._reject_unavailable(name, layer[name], source)
                    elif name not in actions:
                        raise ValueError(f"unsupported {source} keys: {name}")
                self._apply_layer(values, sources, source, layer)
            for name, source in sources.items():
                if source in {"environment", "config"}:
                    values[name] = self._convert(actions[name], values[name], source)
        except (OSError, ValueError) as exc:
            self.error(str(exc))
        return argparse.Namespace(**(values | {"config": config_path})), sources

    def _apply_layer(self, values, sources, source, layer):
        normalized = {}
        spellings = {}
        for name, value in layer.items():
            if name in _UNAVAILABLE:
                continue
            action = self.launch_actions[name]
            field = action.dest
            if isinstance(action, _AliasAction) and source != "cli":
                value = self._convert(action, value, source, name=name)
                if name == "enable_prefix_caching":
                    value = "hash" if value else "none"
            if field in normalized and normalized[field] != value:
                raise ValueError(
                    f"conflicting {source} values for {spellings[field]!r} and {name!r}"
                )
            normalized[field] = value
            spellings[field] = name
        values.update(normalized)
        sources.update(dict.fromkeys(normalized, source))

    @staticmethod
    def _convert(action, value, source, *, name=None):
        name = name or action.dest
        try:
            if name == "enable_prefix_caching":
                return parse_bool(value)
            if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction,
                                   argparse.BooleanOptionalAction)):
                return parse_bool(value)
            if isinstance(action, argparse._AppendAction):
                if source == "environment" and isinstance(value, str):
                    value = [part.strip() for part in value.split(",") if part.strip()]
                if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                    raise ValueError("expected a list of strings")
            elif action.type:
                if value is None and action.type is parse_num_blocks:
                    return None
                if isinstance(value, str):
                    value = action.type(value)
                elif action.type in {int, parse_num_blocks} and type(value) is not int:
                    raise ValueError("expected an integer")
                elif action.type is float and type(value) not in {int, float}:
                    raise ValueError("expected a number")
            elif not isinstance(value, str):
                raise ValueError("expected a string")
            if isinstance(value, float) and not isfinite(value):
                raise ValueError("expected a finite number")
            if action.choices and value not in action.choices:
                raise ValueError(f"expected one of {', '.join(action.choices)}")
            return value
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {source} parameter {name!r}: {exc}") from exc

    @staticmethod
    def _reject_unavailable(name, value, source):
        if name in _SWITCHES and not parse_bool(value):
            return
        raise ValueError(f"{source} option --{name.replace('_', '-')} is not implemented: "
                         f"{_UNAVAILABLE[name]}")


def add_capability_diagnostics(parser: LaunchParser) -> None:
    for name in _UNAVAILABLE:
        flags = {"action": "store_true"} if name in _SWITCHES else {}
        parser.add_argument(f"--{name.replace('_', '-')}", launch=False,
                            help=argparse.SUPPRESS, **flags)
    for modality in ("image", "video"):
        parser.add_argument(f"--limit-mm-per-prompt.{modality}", dest="limit_mm_per_prompt",
                            launch=False, help=argparse.SUPPRESS)


def engine_launch_fields(engine_args, sources: Mapping[str, str]) -> dict[str, Any]:
    """Describe the effective engine arguments without including HTTP secrets."""
    config = asdict(engine_args)
    return {
        "effective_config": config,
        "parameter_sources": {
            name: sources["attention" if name == "attention_backend" else name] for name in config
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
    }
