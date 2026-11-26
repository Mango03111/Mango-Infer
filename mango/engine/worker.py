"""Single-device worker that adapts the native runtime to EngineCore."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import torch

from mango.compute.model_runner import ModelRunner
from mango.compute.runtime import RuntimeConfig, RuntimeRequest, SingleGPURuntime
from mango.control.plan import SchedulePlan, SchedulingSnapshot
from mango.control.request import Request, RequestValidationError
from mango.control.scheduler import Scheduler
from mango.distributed import DistributedConfig
from mango.distributed.parallel_state import initialize_parallel_state, shutdown_parallel_state
from mango.distributed.pp import PipelineStage
from mango.engine.engine_args import EngineArgs
from mango.engine.executor import WorkerResult
from mango.models import ModelConfig, Tokenizer
from mango.quantization.fp8 import checkpoint_quantization
from mango.utils.logging import get_logger, log_fields


class SingleGPUWorker:
    """Owns model execution while leaving request policy to the control plane."""

    def __init__(
        self,
        runtime: SingleGPURuntime,
        *,
        tokenizer: Tokenizer | None = None,
        parallel_state=None,
        owns_parallel_state: bool = False,
    ) -> None:
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.parallel_state = parallel_state
        self.pipeline_stage = None
        self._owns_parallel_state = owns_parallel_state
        self._requests: dict[str, RuntimeRequest] = {}

    @classmethod
    def from_engine_args(cls, args: EngineArgs) -> SingleGPUWorker:
        config = RuntimeConfig(
            context_length=args.context_length,
            block_size=args.block_size,
            num_blocks=args.num_blocks,
            max_batch_size=args.max_batch_size,
            token_budget=args.token_budget,
            attention_backend=args.attention_backend,
            fast_ops=args.fast_ops,
            gpu_metadata=args.gpu_metadata,
            fused_norm_rope=args.fused_norm_rope,
            fused_add_norm=args.fused_add_norm,
            compile_prefill=args.compile_prefill,
            cuda_graph=args.cuda_graph,
            moe_decode_backend=args.moe_decode_backend,
            async_decode=args.async_decode,
            max_completed_requests=args.max_completed_requests,
            prefix_backend=args.prefix_backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            memory_reserve_mb=args.memory_reserve_mb,
            kv_policy=args.kv_policy,
            capacity_action=args.capacity_action,
            max_wait_seconds=args.max_wait_seconds,
            request_timeout_seconds=args.request_timeout_seconds,
        )
        model_config = ModelConfig(args.model, dtype=args.dtype, quantization=args.quantization)
        if args.quantization == "nvfp4":
            raise ValueError(
                "NVFP4 execution is not implemented; the current backend supports fine-grained FP8"
            )
        checkpoint_method = checkpoint_quantization(model_config.hf_config)
        uses_fp8 = args.quantization == "fp8" or (
            args.quantization == "auto" and checkpoint_method == "fp8"
        )
        if uses_fp8 and model_config.is_moe:
            raise ValueError("fine-grained FP8 MoE expert execution is not implemented yet")
        if config.context_length > model_config.max_position_embeddings:
            raise ValueError("context_length exceeds model maximum")
        requested_device = torch.device(args.device)
        parallel_config = DistributedConfig.from_environment(
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            data_parallel_size=args.data_parallel_size,
            backend=args.distributed_backend,
            master_addr=args.master_addr,
            master_port=args.master_port,
        )
        config.resolve_moe_decode_backend(
            model_config, requested_device, distributed=parallel_config.is_distributed,
        )
        if uses_fp8 and (
            parallel_config.tensor_parallel_size > 1
            or parallel_config.pipeline_parallel_size > 1
            or parallel_config.data_parallel_size > 1
        ):
            raise ValueError("quantized execution currently supports single-GPU mode only")
        if parallel_config.is_distributed and checkpoint_method is None:
            from mango.models.qwen3_shards import can_load_qwen3_shard, validate_qwen3_sharding

            if can_load_qwen3_shard(model_config, parallel_config):
                validate_qwen3_sharding(model_config, parallel_config)
        state = initialize_parallel_state(
            parallel_config, device_type=requested_device.type
        )
        device = args.device
        if state.is_distributed and requested_device.type == "cuda":
            device = f"cuda:{state.local_rank}"
        try:
            runner = ModelRunner.from_pretrained(
                model_config, device=device, parallel_state=state, rank_local=True
            )
            tokenizer = Tokenizer.from_pretrained(
                str(model_config.model_path), trust_remote_code=model_config.trust_remote_code
            )
            worker = cls.from_runner(
                runner, config, tokenizer=tokenizer, parallel_state=state, owns_parallel_state=True
            )
        except Exception:
            shutdown_parallel_state()
            raise
        worker.pipeline_stage = PipelineStage.for_model(state, model_config.num_hidden_layers)
        logger = get_logger("worker")
        if logger.isEnabledFor(logging.INFO):
            device = runner.device
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
            uuid = getattr(properties, "uuid", None)
            dtype = str(next(runner.model.parameters()).dtype).removeprefix("torch.")
            num_blocks = worker.runtime.config.num_blocks
            log_fields(
                logger, logging.INFO,
                f"runtime ready on {device} ({config.attention_backend}, {dtype}, {num_blocks} KV blocks)",
                device=str(device), device_name=getattr(properties, "name", None),
                device_uuid=str(uuid) if uuid else None, dtype=dtype, num_blocks=num_blocks,
                quantization=runner.config.quantization_method or "none",
                attention_backend=config.attention_backend, prefix_backend=config.prefix_backend,
                moe_decode_backend=worker.runtime.moe_decode_backend,
            )
        return worker

    @classmethod
    def from_runner(
        cls,
        runner: ModelRunner,
        config: RuntimeConfig | None = None,
        *,
        tokenizer: Tokenizer | None = None,
        parallel_state=None,
        owns_parallel_state: bool = False,
    ) -> SingleGPUWorker:
        """Build a worker from an already loaded runner for embedding and tests."""
        return cls(
            SingleGPURuntime(runner, config), tokenizer=tokenizer,
            parallel_state=parallel_state, owns_parallel_state=owns_parallel_state,
        )

    def add_request(self, request: Request) -> None:
        if request.request_id in self._requests:
            raise ValueError(f"duplicate request_id: {request.request_id}")
        token_ids = request.prompt_token_ids or self._encode_prompt(request.prompt)
        if not token_ids:
            raise RequestValidationError("request prompt produced no tokens")
        request.prompt_token_ids = tuple(token_ids)
        try:
            runtime_request = self.runtime.add_request(
                request.prompt_token_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                sampling_params=request.sampling_params,
                request_id=request.request_id,
                priority=request.priority,
                deadline=request.deadline,
                max_wait_seconds=request.max_wait_seconds,
                submitted_at=request.submitted_at,
            )
        except (ValueError, TypeError) as exc:
            # add_request validates input before adding any live Runtime state.
            raise RequestValidationError(str(exc)) from exc
        self._requests[request.request_id] = runtime_request

    def scheduling_snapshot(self) -> SchedulingSnapshot:
        return self.runtime.scheduling_snapshot()

    def step(self) -> tuple[WorkerResult, ...]:
        """Standalone convenience API; EngineCore supplies its own policy."""
        plan = Scheduler().schedule(self.scheduling_snapshot())
        return self.execute(plan)

    def execute(self, plan: SchedulePlan) -> tuple[WorkerResult, ...]:
        try:
            emitted = self.runtime.execute(plan)
        except Exception:
            # Runtime fences outstanding work and retires failed requests first.
            for request_id, request in tuple(self._requests.items()):
                if request.finished:
                    self._requests.pop(request_id)
                    self.runtime.forget(request_id)
            raise
        emitted_by_request: dict[str, list[int]] = {}
        for request_id, token_id in emitted:
            emitted_by_request.setdefault(request_id, []).append(token_id)

        results: list[WorkerResult] = []
        for request_id, runtime_request in tuple(self._requests.items()):
            tokens = tuple(emitted_by_request.get(request_id, ()))
            if not tokens and not runtime_request.finished:
                continue
            results.append(
                WorkerResult(
                    request_id=request_id,
                    token_ids=tokens,
                    cached_tokens=runtime_request.cached_tokens,
                    finished=runtime_request.finished,
                    finish_reason=runtime_request.finish_reason,
                    error=runtime_request.error,
                )
            )
            if runtime_request.finished:
                self._requests.pop(request_id)
                self.runtime.forget(request_id)
        return tuple(results)

    def cancel(self, request_id: str) -> None:
        if request_id in self._requests:
            self.runtime.cancel(request_id)
            self._requests.pop(request_id)
            self.runtime.forget(request_id)

    def clear_prefix_cache(self) -> None:
        self.runtime.clear_prefix_cache()

    def close(self) -> None:
        try:
            self.runtime.close()
        finally:
            self._requests.clear()
            if self._owns_parallel_state:
                shutdown_parallel_state()
                self._owns_parallel_state = False

    def decode(self, token_ids: list[int] | tuple[int, ...]) -> str:
        if self.tokenizer is None:
            return ""
        return self.tokenizer.decode(token_ids)

    @property
    def metrics(self) -> dict[str, int | float]:
        metrics = dict(self.runtime.stats)
        metrics["worker_requests"] = len(self._requests)
        metrics["worker_unfinished"] = len(self.runtime.requests)
        metrics["runtime_retained_results"] = len(self.runtime._completed)
        metrics["kv_free_blocks"] = self.runtime.pool.manager.free_blocks
        metrics["kv_reserved_blocks"] = self.runtime._reserved
        capacity = self.runtime.capacity
        total = self.runtime.config.num_blocks
        metrics["kv_total_blocks"] = total
        metrics["kv_active_blocks"] = total - self.runtime.pool.available_blocks
        metrics["kv_usage_ratio"] = metrics["kv_active_blocks"] / total
        metrics["kv_resident_usage_ratio"] = (total - metrics["kv_free_blocks"]) / total
        metrics["kv_capacity_bytes"] = total * capacity.bytes_per_block
        metrics["kv_budget_bytes"] = capacity.budget_bytes
        metrics["kv_memory_reserve_bytes"] = capacity.reserve_bytes
        metrics["model_parameter_bytes"] = capacity.model_bytes
        metrics["kv_auto_capacity"] = int(capacity.automatic)
        if self.parallel_state is not None:
            metrics.update({
                "distributed_rank": self.parallel_state.rank,
                "distributed_local_rank": self.parallel_state.local_rank,
                "distributed_world_size": self.parallel_state.config.world_size,
                "tensor_parallel_rank": self.parallel_state.tensor_rank,
                "pipeline_parallel_rank": self.parallel_state.pipeline_rank,
                "data_parallel_rank": self.parallel_state.data_rank,
                "tensor_parallel_size": self.parallel_state.tp_size,
                "pipeline_parallel_size": self.parallel_state.pp_size,
                "data_parallel_size": self.parallel_state.dp_size,
            })
        if self.pipeline_stage is not None:
            metrics["pipeline_first_layer"] = self.pipeline_stage.first_layer
            metrics["pipeline_last_layer"] = self.pipeline_stage.last_layer
        metrics["waiting_requests"] = len(self.runtime.waiting)
        metrics["prefix_cached_blocks"] = self.runtime.pool.prefix.cached_blocks
        metrics["prefix_evictable_blocks"] = len(self.runtime.pool.manager.evictable_blocks)
        metrics["prefix_evictions"] = self.runtime.pool.prefix.evictions
        queries = metrics["prefix_query_tokens"]
        metrics["prefix_hit_ratio"] = metrics["prefix_hit_tokens"] / queries if queries else 0.0
        return metrics

    def encode_text(self, prompt: str) -> tuple[int, ...]:
        if self.tokenizer is None:
            raise ValueError("tokenizer is required when prompt_token_ids are not provided")
        return tuple(self.tokenizer.encode(prompt))

    def encode_chat(self, messages: Iterable[Mapping[str, str]], **template_kwargs) -> tuple[int, ...]:
        if self.tokenizer is None:
            raise ValueError("tokenizer is required when prompt_token_ids are not provided")
        return tuple(self.tokenizer.encode_chat(messages, **template_kwargs))

    def _encode_prompt(self, prompt: str) -> tuple[int, ...]:
        return self.encode_chat(({"role": "user", "content": prompt},))
