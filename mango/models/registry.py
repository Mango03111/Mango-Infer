"""Resolve local checkpoints and select supported native model architectures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelArchitecture:
    hf_architecture: str
    model_type: str
    supports_fp8: bool


_BUILTINS = (
    ModelArchitecture("Qwen3ForCausalLM", "qwen3", supports_fp8=True),
    ModelArchitecture("Qwen3MoeForCausalLM", "qwen3_moe", supports_fp8=False),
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

    def resolve_architecture(self, model_type: str, architectures: tuple[str, ...]) -> ModelArchitecture:
        if architectures:
            for name in architectures:
                entry = _BY_ARCHITECTURE.get(name)
                if entry is not None and entry.model_type == model_type:
                    return entry
        else:
            entry = _BY_MODEL_TYPE.get(model_type)
            if entry is not None:
                return entry
        supported = ", ".join(_BY_ARCHITECTURE)
        declared = ", ".join(architectures) or "none"
        raise ValueError(
            f"unsupported native model architecture: model_type={model_type!r}, "
            f"architectures=[{declared}]; supported architectures: {supported}"
        )
