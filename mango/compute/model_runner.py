"""Dense causal language model loading and generation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from mango.distributed.process_group import ParallelState
from mango.models import ModelConfig, Tokenizer
from mango.quantization import patch_fp8_linears, prepare_quantization
from mango.quantization.fp8 import checkpoint_quantization


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    token_ids: tuple[int, ...]
    prompt_token_count: int


class ModelRunner:
    """Loads a causal model and exposes inference primitives.

    The native runtime consumes Qwen3 and Qwen3-MoE decoders with its own
    paged attention and execution loop. Dense TP/PP can load checkpoint shards
    directly for the native Engine. Other loads go through Transformers.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        *,
        device: str | torch.device | None = None,
        model: torch.nn.Module | None = None,
        parallel_state: ParallelState | None = None,
    ) -> None:
        self.config = model_config
        self.parallel_state = parallel_state
        self.device = self._resolve_device(device)
        self.model = model
        if self.model is not None:
            self.model.to(self.device).eval()
            self._apply_parallelism()

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path | ModelConfig,
        *,
        device: str | torch.device | None = None,
        low_cpu_mem_usage: bool = True,
        rank_local: bool = False,
        parallel_state: ParallelState | None = None,
    ) -> ModelRunner:
        model_config = model if isinstance(model, ModelConfig) else ModelConfig(model)
        runner = cls(model_config, device=device, parallel_state=parallel_state)
        runner.load(low_cpu_mem_usage=low_cpu_mem_usage, rank_local=rank_local)
        return runner

    def load(self, *, low_cpu_mem_usage: bool = True, rank_local: bool = False) -> None:
        if self.model is not None:
            return
        state = self.parallel_state
        if (
            rank_local and state is not None and (state.tp_size > 1 or state.pp_size > 1)
            and self.config.quantization != "fp8"
            and checkpoint_quantization(self.config.hf_config) is None
        ):
            from mango.models.qwen3_shards import can_load_qwen3_shard, load_qwen3_shard

            if can_load_qwen3_shard(self.config, state.config):
                self.model = load_qwen3_shard(self.config, state, self.device, self._torch_dtype())
                return
        if self.config.is_moe:
            from mango.models import validate_qwen3_moe_checkpoint

            validate_qwen3_moe_checkpoint(self.config.model_path, self.config.hf_config)
        kwargs: dict[str, object] = {
            "config": self.config.hf_config,
            "trust_remote_code": self.config.trust_remote_code,
            "local_files_only": True,
            "low_cpu_mem_usage": low_cpu_mem_usage,
        }
        self.config.quantization_method = prepare_quantization(
            self.config.hf_config, self.config.quantization, self.device
        )
        if (
            self.config.quantization == "fp8"
            and checkpoint_quantization(self.config.hf_config) is None
        ):
            from transformers.utils.quantization_config import FineGrainedFP8Config

            kwargs["quantization_config"] = FineGrainedFP8Config(
                activation_scheme="dynamic", weight_block_size=(128, 128)
            )
        dtype = self._torch_dtype()
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        loaded, info = AutoModelForCausalLM.from_pretrained(
            self.config.model_path, output_loading_info=True, **kwargs
        )
        if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
            raise ValueError(f"checkpoint is incomplete or incompatible: {info}")
        if self.config.quantization_method == "fp8":
            patch_fp8_linears(loaded)
        self.model = loaded
        self.model.to(self.device).eval()
        self._apply_parallelism()

    def _apply_parallelism(self) -> None:
        if self.parallel_state is None or self.parallel_state.tp_size == 1:
            return
        from mango.distributed.tp import apply_tensor_parallel

        apply_tensor_parallel(self.model, self.parallel_state)
        self.model._mango_parallel_state = self.parallel_state
        self.model.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = True,
    ) -> CausalLMOutputWithPast:
        self._require_loaded()
        self._require_reference_model()
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        if position_ids is not None:
            position_ids = position_ids.to(self.device)
        with torch.inference_mode():
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        eos_token_id: int | list[int] | None = None,
    ) -> tuple[int, ...]:
        self._require_loaded()
        self._require_reference_model()
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("generate currently expects input_ids with shape [1, sequence]")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        do_sample = temperature > 0
        kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
        }
        if do_sample:
            kwargs["temperature"] = temperature
        if eos_token_id is not None:
            kwargs["eos_token_id"] = eos_token_id
        with torch.inference_mode():
            output = self.model.generate(input_ids.to(self.device), **kwargs)
        prompt_tokens = input_ids.shape[1]
        return tuple(int(token) for token in output[0, prompt_tokens:].tolist())

    def generate_chat(
        self,
        messages: Iterable[Mapping[str, str]],
        tokenizer: Tokenizer,
        *,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
    ) -> GenerationResult:
        prompt_ids = tokenizer.encode_chat(messages)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        token_ids = self.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_token_id=tokenizer.eos_token_id,
        )
        return GenerationResult(
            text=tokenizer.decode(token_ids),
            token_ids=token_ids,
            prompt_token_count=len(prompt_ids),
        )

    def _require_loaded(self) -> None:
        if self.model is None:
            self.load()

    def _require_reference_model(self) -> None:
        if getattr(self.model, "_mango_weight_shard", None) is not None:
            raise ValueError("rank-local Qwen3 execution requires the native Engine")

    def _resolve_device(self, device: str | torch.device | None) -> torch.device:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        return resolved

    def _torch_dtype(self) -> torch.dtype | None:
        if self.config.dtype == "auto":
            configured = getattr(self.config.hf_config, "torch_dtype", None)
            if configured in (torch.float16, torch.bfloat16, torch.float32):
                return configured
            return torch.float16 if self.device.type == "cuda" else torch.float32
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.config.dtype]
