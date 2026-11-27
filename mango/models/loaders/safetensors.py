"""Read local Safetensors headers and materialize only requested tensor slices."""

from __future__ import annotations

from pathlib import Path

from safetensors import safe_open


def open_shard(path: Path):
    return safe_open(path, framework="pt", device="cpu")


def _checkpoint_headers(model_path: str | Path):
    seen: set[str] = set()
    for path in sorted(Path(model_path).glob("*.safetensors")):
        with open_shard(path) as shard:
            for name in shard.keys():  # noqa: SIM118
                if name in seen:
                    raise ValueError(f"duplicate checkpoint parameter: {name}")
                seen.add(name)
                yield path, name, shard


def checkpoint_tensor_files(model_path: str | Path) -> dict[str, Path]:
    return {name: path for path, name, _ in _checkpoint_headers(model_path)}


def checkpoint_tensor_names(model_path: str | Path) -> tuple[str, ...]:
    return tuple(sorted(checkpoint_tensor_files(model_path)))


def checkpoint_tensor_shapes(model_path: str | Path) -> dict[str, tuple[int, ...]]:
    return {
        name: tuple(shard.get_slice(name).get_shape())
        for _, name, shard in _checkpoint_headers(model_path)
    }


def read_tensor(shard, name: str, expected_shape, selection=None):
    window = shard.get_slice(name)
    shape = tuple(window.get_shape())
    if shape != tuple(expected_shape):
        raise ValueError(f"checkpoint shape mismatch for {name}: {shape} != {tuple(expected_shape)}")
    return shard.get_tensor(name) if selection is None else window[selection]
