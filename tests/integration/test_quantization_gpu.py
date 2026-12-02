"""FP8 correctness checks that require an available CUDA GPU."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mango.engine import Engine, EngineArgs
from mango.models import Tokenizer
from mango.quantization.fp8 import MergedFP8Projections, apply_linear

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


@pytest.mark.parametrize("rows", [1, 17])
@pytest.mark.parametrize("widths", [(384, 256, 256), (384, 384)], ids=["qkv", "gate_up"])
def test_merged_fp8_matches_separate_projections(rows, widths):
    torch.manual_seed(41)
    inputs = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    projections = []
    for index, width in enumerate(widths):
        projection = torch.nn.Linear(
            256, width, bias=index != 1, device="cuda", dtype=torch.bfloat16
        )
        magnitude = (0.02, 0.1, 0.3)[index]
        weight, scales = _quantize_weight(projection.weight.detach() * magnitude)
        projection.weight = torch.nn.Parameter(weight, requires_grad=False)
        projection.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
        projection.block_size = (128, 128)
        projections.append(projection)

    expected = [apply_linear(projection, inputs) for projection in projections]
    fused = MergedFP8Projections(*projections)
    weight_storage = fused.weight.untyped_storage().data_ptr()
    scale_storage = fused.weight_scale_inv.untyped_storage().data_ptr()
    for projection, output, reference in zip(projections, fused(inputs), expected, strict=True):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
        torch.testing.assert_close(apply_linear(projection, inputs), reference, rtol=0, atol=0)
        assert projection.weight.untyped_storage().data_ptr() == weight_storage
        assert projection.weight_scale_inv.untyped_storage().data_ptr() == scale_storage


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
        runtime = engine.core.executor.runtime
        runtime.eos = set()
        layer = runtime.model.backbone.layers[0]
        attention = layer.self_attn
        qkv = (attention.q_proj, attention.k_proj, attention.v_proj)
        gate_up = (layer.mlp.gate_proj, layer.mlp.up_proj)
        qkv_rows = []
        gate_up_rows = []

        def check_outputs(projections, rows, _module, inputs, outputs):
            hidden = inputs[0]
            rows.append(hidden.shape[0])
            for projection, output in zip(projections, outputs, strict=True):
                reference = apply_linear(projection, hidden)
                torch.testing.assert_close(output, reference, rtol=0, atol=0)

        tokenizer = Tokenizer.from_pretrained(str(model_path))
        prompt_ids = tokenizer.encode_chat([{"role": "user", "content": "Explain KV cache."}])
        with (
            runtime.model.qkv_fp8[0].register_forward_hook(partial(check_outputs, qkv, qkv_rows)),
            runtime.model.gate_up_fp8[0].register_forward_hook(
                partial(check_outputs, gate_up, gate_up_rows)
            ),
        ):
            request_id = engine.submit_tokens(prompt_ids, max_new_tokens=2)
            engine.wait(request_id)
        assert len(engine.output(request_id).token_ids) == 2
        assert qkv_rows == gate_up_rows == [len(prompt_ids), 1]
        assert runtime.runner.config.quantization_method == "fp8"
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


def test_experimental_fp8_linear_handles_new_inputs_after_warmup():
    from mango.quantization.triton_fp8 import fp8_blockwise_linear

    torch.manual_seed(780)
    weight, scales = _quantize_weight(torch.randn((1024, 2048), device="cuda") * 0.04)
    for _ in range(2):
        x = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16)
        expected = fp8_blockwise_linear(x, weight, scales, (128, 128))
        actual = fp8_blockwise_linear(x, weight, scales, (128, 128), optimized=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fused_add_norm_fp8_linear_matches_separate_triton_ops():
    from mango.compute.fused import _add_norm
    from mango.quantization.triton_fp8 import fp8_blockwise_linear, fp8_linear_after_add_norm

    torch.manual_seed(781)
    shape = (4, 256)
    inputs = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(inputs)
    norm_weight = torch.ones(256, device="cuda", dtype=torch.bfloat16)
    weight, scales = _quantize_weight(torch.randn((384, 256), device="cuda") * 0.04)
    normalized, expected_sum = torch.empty_like(inputs), torch.empty_like(inputs)
    _add_norm[(shape[0],)](
        inputs, residual, norm_weight, normalized, expected_sum,
        shape[1], 1e-6, shape[1], enable_fp_fusion=False,
    )
    expected = fp8_blockwise_linear(normalized, weight, scales, (128, 128), optimized=True)
    actual, summed = fp8_linear_after_add_norm(
        inputs, residual, norm_weight, 1e-6, weight, scales, (128, 128),
    )
    torch.testing.assert_close(summed, expected_sum, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
