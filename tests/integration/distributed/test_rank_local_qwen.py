"""Rank-local safetensors, KV and sampling across a combined model replica."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, SingleGPURuntime
from mango.distributed import DistributedConfig
from mango.distributed.process_group import initialize_parallel_state, shutdown_parallel_state
from mango.models import ModelConfig
from mango.sampling import SamplingParams


def _generate(runtime):
    requests = [
        runtime.add_request(
            prompt,
            sampling_params=SamplingParams(
                max_new_tokens=4, temperature=temperature, ignore_eos=True, seed=13,
            ),
        )
        for prompt, temperature in [([1, 34, 2, 35, 3, 36], 0), ([60, 4, 54, 5, 50], 0.8)]
    ]
    runtime.run()
    assert runtime.pool.manager.free_blocks == 8
    assert all(len(request.generated_ids) == 4 for request in requests)
    return [request.generated_ids for request in requests]


def _runtime(runner):
    return SingleGPURuntime(
        runner, RuntimeConfig(context_length=64, block_size=4, num_blocks=8, token_budget=16),
    )


def _worker(rank, port, path, expected):
    torch.set_num_threads(1)
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
        LOCAL_RANK=str(rank), WORLD_SIZE="4",
    )
    state = initialize_parallel_state(
        DistributedConfig.from_environment(
            tensor_parallel_size=2, pipeline_parallel_size=2, backend="gloo",
        ),
        device_type="cpu",
    )
    try:
        runner = ModelRunner.from_pretrained(
            ModelConfig(path, dtype="float32"), device="cpu", parallel_state=state, rank_local=True,
        )
        runtime = _runtime(runner)
        try:
            stage = runner.model.model
            assert (stage.embed_tokens is None) == (state.pipeline_rank == 1)
            assert (stage.norm is None) == (state.pipeline_rank == 0)
            assert (runner.model.lm_head is None) == (state.pipeline_rank == 0)
            vocabulary = stage.embed_tokens if state.pipeline_rank == 0 else runner.model.lm_head
            assert vocabulary.weight.shape == (32, 32)
            assert len(stage.layers) == 1
            assert runtime.model.qkv_weights[0].shape == (32, 32)
            assert runtime.model.gate_up_weights[0].shape == (64, 32)
            assert runtime.pool.key_cache.shape == (1, 8, 4, 1, 8)
            assert _generate(runtime) == expected

            torch.manual_seed(rank)
            request = runtime.add_request([31, 32], max_new_tokens=4, temperature=1, ignore_eos=True)
            runtime.run()
            generated = [None] * dist.get_world_size()
            dist.all_gather_object(generated, request.generated_ids)
            assert all(tokens == request.generated_ids for tokens in generated)
        finally:
            runtime.close()
    finally:
        shutdown_parallel_state()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_combined_tensor_pipeline_checkpoint_and_generation(tmp_path, tiny_dense_runner):
    tiny_dense_runner.model.save_pretrained(tmp_path, max_shard_size="10KB")
    assert len(list(tmp_path.glob("*.safetensors"))) > 1
    runtime = _runtime(tiny_dense_runner)
    try:
        expected = _generate(runtime)
    finally:
        runtime.close()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, tmp_path, expected), nprocs=4, join=True)
