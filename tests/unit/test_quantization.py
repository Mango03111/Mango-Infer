from types import SimpleNamespace

import pytest
import torch

from mango.engine import EngineArgs
from mango.quantization import is_fp8_linear, prepare_quantization


def test_quantization_argument_is_validated():
    with pytest.raises(ValueError, match="quantization"):
        EngineArgs(model="model", quantization="int4")


def test_prepare_quantization_rejects_nvfp4_until_backend_exists():
    with pytest.raises(ValueError, match="NVFP4 execution is not implemented"):
        prepare_quantization(SimpleNamespace(quantization_config=None), "nvfp4", torch.device("cpu"))


def test_auto_quantization_leaves_dense_checkpoint_unchanged():
    config = SimpleNamespace(quantization_config=None)
    assert prepare_quantization(config, "auto", torch.device("cpu")) is None
    assert config.quantization_config is None


def test_none_quantization_requests_dequantized_loading_for_fp8_checkpoint():
    config = SimpleNamespace(
        quantization_config={"quant_method": "fp8", "dequantize": False}
    )
    assert prepare_quantization(config, "none", torch.device("cpu")) is None
    assert config.quantization_config["dequantize"] is True


def test_fp8_metadata_requires_supported_cuda():
    config = SimpleNamespace(quantization_config={"quant_method": "fp8"})
    with pytest.raises(ValueError, match="requires a CUDA device"):
        prepare_quantization(config, "auto", torch.device("cpu"))


def test_quantized_linear_detection_requires_fp8_weight_and_scale():
    module = torch.nn.Linear(8, 4, bias=False)
    assert not is_fp8_linear(module)
    module.weight = torch.nn.Parameter(
        torch.empty((4, 8), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    module.weight_scale_inv = torch.nn.Parameter(torch.ones((1, 1)), requires_grad=False)
    assert is_fp8_linear(module)
