"""Optional compilation and CUDA Graph execution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class ExecutionOptions:
    enable_compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_dynamic: bool = True
    enable_cuda_graph: bool = False


def maybe_compile(module: torch.nn.Module, options: ExecutionOptions) -> torch.nn.Module:
    if not options.enable_compile:
        return module
    if not hasattr(torch, "compile"):
        raise RuntimeError("this PyTorch build does not provide torch.compile")
    return torch.compile(
        module,
        mode=options.compile_mode,
        dynamic=options.compile_dynamic,
    )


class CUDAGraphRunner:
    """Captures a fixed-shape callable and replays it with static tensors."""

    def __init__(self, module: torch.nn.Module) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA Graph execution requires CUDA")
        self.module = module
        self.graph = torch.cuda.CUDAGraph()
        self._static_inputs: tuple[torch.Tensor, ...] | None = None
        self._output: Any = None
        self._captured = False

    def capture(self, *inputs: torch.Tensor) -> Any:
        if not inputs or any(t.device.type != "cuda" for t in inputs):
            raise ValueError("CUDA Graph inputs must be non-empty CUDA tensors")
        self._static_inputs = tuple(t.clone() for t in inputs)
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph):
            self._output = self.module(*self._static_inputs)
        self._captured = True
        return self._output

    def replay(self, *inputs: torch.Tensor) -> Any:
        if not self._captured or self._static_inputs is None:
            raise RuntimeError("capture must be called before replay")
        if len(inputs) != len(self._static_inputs):
            raise ValueError("replay input count differs from captured input count")
        for static, current in zip(self._static_inputs, inputs):
            if static.shape != current.shape or static.dtype != current.dtype:
                raise ValueError("replay inputs must match captured shapes and dtypes")
            static.copy_(current)
        self.graph.replay()
        return self._output
