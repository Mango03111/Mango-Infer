"""Resolve local checkpoints and select supported native model architectures."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mango.models.interfaces import ModelAdapter


@dataclass(frozen=True, slots=True)
class ModelArchitecture:
    hf_architecture: str
    model_type: str
    supports_fp8: bool
    adapter_module: str

    def load_adapter(self) -> ModelAdapter:
        return import_module(self.adapter_module).ADAPTER


_QWEN3 = "mango.models.architectures.qwen3.adapter"
_QWEN35 = "mango.models.architectures.qwen3_5.adapter"
_BUILTINS = (
    ModelArchitecture("Qwen3_5ForCausalLM", "qwen3_5_text", False, _QWEN35),
    ModelArchitecture("Qwen3_5ForConditionalGeneration", "qwen3_5", False, _QWEN35),
    ModelArchitecture("Qwen3ForCausalLM", "qwen3", supports_fp8=True, adapter_module=_QWEN3),
    ModelArchitecture("Qwen3MoeForCausalLM", "qwen3_moe", supports_fp8=False, adapter_module=_QWEN3),
)
_BY_ARCHITECTURE = {entry.hf_architecture: entry for entry in _BUILTINS}
_BY_MODEL_TYPE = {entry.model_type: entry for entry in _BUILTINS}


class ModelRegistry:
    """Resolve paths and match checkpoint metadata before model construction."""

    def resolve(self, model: str | Path) -> Path:
        path = Path(model).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"model directory does not exist: {path}")
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"model directory has no config.json: {path}")
        return path

    def find_architecture(self, model_type: str, architectures: tuple[str, ...]) -> ModelArchitecture | None:
        if not architectures:
            return _BY_MODEL_TYPE.get(model_type)
        for name in architectures:
            entry = _BY_ARCHITECTURE.get(name)
            if entry is not None and entry.model_type == model_type:
                return entry
        return None

    def resolve_architecture(self, model_type: str, architectures: tuple[str, ...]) -> ModelArchitecture:
        entry = self.find_architecture(model_type, architectures)
        if entry is not None:
            return entry
        supported = ", ".join(_BY_ARCHITECTURE)
        declared = ", ".join(architectures) or "none"
        raise ValueError(
            f"unsupported native model architecture: model_type={model_type!r}, "
            f"architectures=[{declared}]; supported architectures: {supported}"
        )
