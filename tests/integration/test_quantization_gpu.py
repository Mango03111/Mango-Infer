"""FP8 correctness checks that require an available CUDA GPU."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mango.engine import Engine, EngineArgs
from mango.models import Tokenizer

pytestmark = pytest.mark.skipif(
    os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="set MANGO_GPU_TESTS=1 on a free CUDA device",
)


def _quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = weight.float().reshape(weight.shape[0] // 128, 128, weight.shape[1] // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1.0e-12) / 448.0
    quantized = (blocks / scale).to(torch.float8_e4m3fn)
    return quantized.reshape_as(weight), scale.reshape(weight.shape[0] // 128, weight.shape[1] // 128)


def test_blockwise_fp8_linear_matches_dequantized_reference():
    from mango.quantization.triton_fp8 import fp8_blockwise_linear

    torch.manual_seed(41)
    inputs = torch.randn((9, 256), device="cuda", dtype=torch.bfloat16)
    source_weight = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.04
    weight, scale_inv = _quantize_weight(source_weight)
    output = fp8_blockwise_linear(inputs, weight, scale_inv, (128, 128))
    dequantized_weight = weight.float().reshape(2, 128, 2, 128)
    dequantized_weight = (dequantized_weight * scale_inv[:, None, :, None]).reshape_as(source_weight)
    reference = F.linear(inputs.float(), dequantized_weight)
    torch.testing.assert_close(output.float(), reference, rtol=0.06, atol=0.12)


def test_prequantized_qwen_checkpoint_runs_through_mango_engine():
    model_path = Path(os.environ.get("MANGO_TEST_FP8_MODEL", ""))
    if not model_path.is_dir():
        pytest.skip("set MANGO_TEST_FP8_MODEL to a local Qwen3 FP8 checkpoint")
    engine = Engine.from_pretrained(
        EngineArgs(
            model=str(model_path),
            device="cuda:0",
            quantization="auto",
            context_length=512,
            block_size=256,
            num_blocks=4,
            token_budget=128,
        )
    )
    try:
        engine.core.executor.runtime.eos = set()
        tokenizer = Tokenizer.from_pretrained(str(model_path))
        prompt_ids = tokenizer.encode_chat([{"role": "user", "content": "Explain KV cache."}])
        request_id = engine.submit_tokens(prompt_ids, max_new_tokens=2)
        engine.wait(request_id)
        assert len(engine.output(request_id).token_ids) == 2
        assert engine.core.executor.runtime.runner.config.quantization_method == "fp8"
    finally:
        engine.close()


def test_dense_qwen_checkpoint_can_be_quantized_during_loading():
    model_path = Path(os.environ.get("MANGO_TEST_MODEL", ""))
    if not model_path.is_dir():
        pytest.skip("set MANGO_TEST_MODEL to a local dense Qwen3 checkpoint")
    engine = Engine.from_pretrained(
        EngineArgs(
            model=str(model_path),
            device="cuda:0",
            quantization="fp8",
            context_length=512,
            block_size=256,
            num_blocks=4,
            token_budget=128,
        )
    )
    try:
        engine.core.executor.runtime.eos = set()
        tokenizer = Tokenizer.from_pretrained(str(model_path))
        prompt_ids = tokenizer.encode_chat([{"role": "user", "content": "Explain KV cache."}])
        request_id = engine.submit_tokens(prompt_ids, max_new_tokens=2)
        engine.wait(request_id)
        assert len(engine.output(request_id).token_ids) == 2
        runner = engine.core.executor.runtime.runner
        assert runner.config.quantization_method == "fp8"
        assert runner.model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float8_e4m3fn
    finally:
        engine.close()
