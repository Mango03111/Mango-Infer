import pytest
import torch

from mango.compute import AttentionBackend, ExecutionOptions, attention_forward, maybe_compile


def test_sdpa_attention_matches_reference_for_grouped_query_heads() -> None:
    query = torch.randn(1, 4, 3, 8)
    key = torch.randn(1, 2, 3, 8)
    value = torch.randn(1, 2, 3, 8)
    output = attention_forward(query, key, value, backend=AttentionBackend.SDPA)
    reference = torch.nn.functional.scaled_dot_product_attention(
        query,
        key.repeat_interleave(2, dim=1),
        value.repeat_interleave(2, dim=1),
    )
    assert torch.allclose(output, reference)


def test_attention_backend_rejects_incompatible_heads() -> None:
    query = torch.randn(1, 3, 2, 4)
    key = torch.randn(1, 2, 2, 4)
    with pytest.raises(ValueError, match="divisible"):
        attention_forward(query, key, key, backend=AttentionBackend.SDPA)


def test_compile_wrapper_can_be_disabled() -> None:
    module = torch.nn.Linear(4, 4)
    assert maybe_compile(module, ExecutionOptions()) is module


def test_cuda_graph_requires_cuda() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA Graph availability is tested by the GPU smoke test")
    from mango.compute import CUDAGraphRunner

    with pytest.raises(RuntimeError, match="requires CUDA"):
        CUDAGraphRunner(torch.nn.Identity())
