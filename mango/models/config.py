"""Model configuration loaded from a local Hugging Face checkpoint."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from transformers import AutoConfig, PretrainedConfig


@dataclass(slots=True)
class ModelConfig:
    """Validated model metadata used by the runtime and model runner."""

    model: str | os.PathLike[str]
    dtype: str = "auto"
    quantization: str = "auto"
    trust_remote_code: bool = True
    hf_config: PretrainedConfig = field(init=False)
    model_path: Path = field(init=False)
    quantization_method: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model).expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"model directory does not exist: {self.model_path}")
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"model config not found: {self.model_path / 'config.json'}")
        if self.dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("dtype must be auto, float16, bfloat16, or float32")
        if self.quantization not in {"auto", "none", "fp8", "nvfp4"}:
            raise ValueError("quantization must be auto, none, fp8, or nvfp4")
        self.hf_config = AutoConfig.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
        )

    @property
    def model_type(self) -> str:
        return str(self.hf_config.model_type)

    @property
    def is_moe(self) -> bool:
        """Whether the checkpoint uses a sparse mixture-of-experts decoder."""

        return self.model_type.endswith("_moe") or int(
            getattr(self.hf_config, "num_experts", 0) or 0
        ) > 0

    @property
    def num_experts(self) -> int:
        return int(getattr(self.hf_config, "num_experts", 0) or 0)

    @property
    def num_experts_per_tok(self) -> int:
        return int(getattr(self.hf_config, "num_experts_per_tok", 0) or 0)

    @property
    def moe_intermediate_size(self) -> int:
        return int(getattr(self.hf_config, "moe_intermediate_size", 0) or 0)

    @property
    def shared_expert_intermediate_size(self) -> int:
        return int(getattr(self.hf_config, "shared_expert_intermediate_size", 0) or 0)

    @property
    def vocab_size(self) -> int:
        return int(self.hf_config.vocab_size)

    @property
    def hidden_size(self) -> int:
        return int(self.hf_config.hidden_size)

    @property
    def num_hidden_layers(self) -> int:
        return int(self.hf_config.num_hidden_layers)

    @property
    def num_attention_heads(self) -> int:
        return int(self.hf_config.num_attention_heads)

    @property
    def num_key_value_heads(self) -> int:
        return int(
            getattr(self.hf_config, "num_key_value_heads", self.num_attention_heads)
        )

    @property
    def head_dim(self) -> int:
        configured = getattr(self.hf_config, "head_dim", None)
        return int(configured or self.hidden_size // self.num_attention_heads)

    @property
    def max_position_embeddings(self) -> int:
        return int(getattr(self.hf_config, "max_position_embeddings", 2048))
