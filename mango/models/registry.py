"""Model path resolution without embedding download or serving policy."""

from __future__ import annotations

from pathlib import Path


class ModelRegistry:
    """Resolves local model directories and rejects ambiguous paths early."""

    def resolve(self, model: str | Path) -> Path:
        path = Path(model).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"model directory does not exist: {path}")
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"model directory has no config.json: {path}")
        return path
