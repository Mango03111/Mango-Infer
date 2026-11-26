import os

import pytest
import torch
from transformers import Qwen3MoeConfig

from mango.compute.layers.moe import SparseMoEBlock


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_sparse_moe_block_gpu_matches_cpu_reference():
    torch.manual_seed(23)
    config = Qwen3MoeConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
    )
    cpu_block = SparseMoEBlock(config).float().eval()
    gpu_block = SparseMoEBlock(config).float().cuda().eval()
    gpu_block.load_state_dict(cpu_block.state_dict())
    hidden = torch.randn(12, config.hidden_size)
    with torch.inference_mode():
        expected = cpu_block(hidden)
        actual = gpu_block(hidden.cuda()).cpu()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_sparse_moe_block_gpu_runs_prefill_and_decode_shapes():
    config = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        moe_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=64,
    )
    block = SparseMoEBlock(config).half().cuda().eval()
    with torch.inference_mode():
        prefill = block(torch.randn(16, config.hidden_size, device="cuda", dtype=torch.float16))
        decode = block(torch.randn(1, config.hidden_size, device="cuda", dtype=torch.float16))
    assert prefill.shape == (16, config.hidden_size)
    assert decode.shape == (1, config.hidden_size)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_native_moe_runtime_gpu_prefill_and_decode():
    from transformers import Qwen3MoeForCausalLM

    from mango.compute.model_runner import ModelRunner
    from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
    from mango.models import ModelConfig

    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    model_config = object.__new__(ModelConfig)
    model_config.model = "tiny-moe"
    model_config.dtype = "float16"
    model_config.trust_remote_code = False
    model_config.hf_config = config
    model_config.model_path = None
    runner = ModelRunner(
        model_config,
        device="cuda",
        model=Qwen3MoeForCausalLM(config).half().eval(),
    )
    runtime = SingleGPURuntime(
        runner,
        RuntimeConfig(
            context_length=64,
            block_size=4,
            num_blocks=16,
            max_batch_size=2,
            token_budget=8,
        ),
    )
    request = runtime.add_request([1, 2, 3], max_new_tokens=2, ignore_eos=True)
    runtime.run()
    assert len(request.generated_ids) == 2
    assert request.finish_reason == "length"
    assert runtime.pool.manager.free_blocks == 16
    runtime.close()


def test_moe_triton_decode_reuses_graphs_across_pages_and_batches():
    if os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("set MANGO_GPU_TESTS=1 on a free CUDA device")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Triton MoE Decode requires SM 8.0 or newer")
    pytest.importorskip("flash_attn")
    pytest.importorskip("triton")

    from transformers import Qwen3MoeForCausalLM

    from mango.compute.model_runner import ModelRunner
    from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
    from mango.models import ModelConfig

    checkpoint = os.environ.get("MANGO_MOE_TEST_MODEL")
    if checkpoint:
        runner = ModelRunner.from_pretrained(
            ModelConfig(checkpoint, dtype="bfloat16"), device="cuda:0",
        )
    else:
        torch.manual_seed(71)
        config = Qwen3MoeConfig(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2,
            max_position_embeddings=512, norm_topk_prob=True,
        )
        model_config = object.__new__(ModelConfig)
        model_config.model = "tiny-moe-graph"
        model_config.dtype = "bfloat16"
        model_config.trust_remote_code = False
        model_config.hf_config = config
        model_config.model_path = None
        runner = ModelRunner(
            model_config, device="cuda:0", model=Qwen3MoeForCausalLM(config).bfloat16().eval(),
        )
    workloads = (
        ([8, 13, 4],),
        ([7, 12, 20],),
        ([13, 14, 15] * 85, [1, 3, 5]),
        ([5, 7], [6, 9], [8, 11], [10, 13]),
        ([5, 7], [6, 9], [8, 11], [10, 13], [12, 15]),
    )
    results = {}
    for mode in ("torch", "triton", "graph", "async"):
        graph = mode in {"graph", "async"}
        runtime = SingleGPURuntime(runner, RuntimeConfig(
            context_length=512, num_blocks=16, max_batch_size=5, token_budget=512,
            attention_backend="flash", cuda_graph=graph, async_decode=mode == "async",
            moe_decode_backend=mode if mode in {"torch", "triton"} else "auto",
        ))
        try:
            results[mode] = []
            for prompts in workloads:
                requests = [runtime.add_request(p, max_new_tokens=8, ignore_eos=True) for p in prompts]
                runtime.run()
                assert all(r.finish_reason == "length" for r in requests)
                assert runtime.pool.manager.free_blocks == 16
                results[mode].append([r.generated_ids for r in requests])
            if graph:
                assert set(runtime._graphs) == {1, 2, 4}
                assert runtime.stats["graph_replays"] > runtime.stats["graph_captures"]
                assert runtime.stats["gpu_metadata_updates"] > 0
                assert runtime.stats["graph_eager_fallbacks"] > 0
            if mode == "async":
                cancelled = runtime.add_request([1, 3, 5], max_new_tokens=8, ignore_eos=True)
                runtime.step()
                runtime.step()
                assert runtime._pending is not None
                runtime.cancel(cancelled.request_id)
                remaining = runtime.add_request([3, 5, 7], max_new_tokens=4, ignore_eos=True)
                runtime.run()
                assert cancelled.finish_reason == "cancelled"
                assert len(remaining.generated_ids) == 4
                assert runtime.pool.manager.free_blocks == 16
                assert runtime.stats["lookahead_steps"] > 0
        finally:
            runtime.close()
    assert results["graph"] == results["async"] == results["triton"]
    assert results["torch"][-1] == results["triton"][-1]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_triton_experts_match_torch_under_changed_routes(dtype):
    if os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("set MANGO_GPU_TESTS=1 on a free CUDA device")
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Triton MoE Decode requires SM 8.0 or newer")
    pytest.importorskip("triton")

    from mango.compute.layers.moe.experts import apply_swiglu_experts
    from mango.compute.layers.moe.triton_decode import decode_experts

    torch.manual_seed(54)
    hidden = torch.randn(8, 80, device="cuda", dtype=dtype) * 0.1
    up = torch.randn(4, 80, 72, device="cuda", dtype=dtype).transpose(1, 2) * 0.1
    down = torch.randn(4, 80, 36, device="cuda", dtype=dtype) * 0.1
    original = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device="cuda")
    updated = torch.tensor([3, 0, 2, 3, 0, 1, 3, 0], device="cuda")
    static_ids = original.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode():
        with torch.cuda.stream(stream):
            decode_experts(hidden, static_ids, up, down)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = decode_experts(hidden, static_ids, up, down)
        for ids in (original, updated):
            static_ids.copy_(ids)
            graph.replay()
            reference = apply_swiglu_experts(hidden, ids, up, down)
            torch.testing.assert_close(output, reference, atol=2e-5, rtol=0.012)


def test_compiled_moe_route_and_combine_preserve_eager_reductions():
    if os.environ.get("MANGO_GPU_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("set MANGO_GPU_TESTS=1 on a free CUDA device")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    pytest.importorskip("triton")
    from mango.compute.layers.moe import combine_tokens, dispatch_tokens, route_experts

    def step(hidden, router_logits):
        routing = route_experts(router_logits, 8)
        packed, plan = dispatch_tokens(hidden, routing.expert_ids, routing.weights)
        expert_outputs = packed * plan.expert_ids.remainder(7).unsqueeze(-1)
        return routing.expert_ids, routing.weights, combine_tokens(expert_outputs, plan)

    torch.manual_seed(52)
    compiled = torch.compile(
        step, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False},
    )
    for count in (256, 16):
        hidden = torch.randn(count, 64, device="cuda", dtype=torch.bfloat16)
        logits = torch.randn(count, 128, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            expected = step(hidden, logits)
            actual = compiled(hidden, logits)
        for reference, result in zip(expected, actual, strict=True):
            torch.testing.assert_close(result, reference, atol=0, rtol=0)
