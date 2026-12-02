"""Single-device request loop with paged KV and continuous batching."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from itertools import count as request_counter
from uuid import uuid4

import torch
import torch.distributed as dist

from mango.compute.model_runner import ModelRunner
from mango.compute.sampling import sample_batch
from mango.control.plan import (
    RequestState,
    SchedulePlan,
    SchedulingLimits,
    SchedulingSnapshot,
)
from mango.control.scheduler import Scheduler
from mango.control.validation import validate_plan
from mango.distributed.communication import Communicator
from mango.kv import PagedKVCache
from mango.kv.capacity import KVCapacityError, estimate_capacity, validate_capacity_options
from mango.kv.hybrid_prefix import HybridPrefixCache
from mango.kv.recurrent_state import RecurrentStatePool, snapshot_capacity
from mango.models.interfaces import ExecutionOptions, NativeModel, RecurrentModel
from mango.sampling import SamplingParams, resolve_sampling


@dataclass(frozen=True)
class RuntimeConfig:
    context_length: int = 2048
    block_size: int = 256
    num_blocks: int | None = 32
    max_batch_size: int = 8
    token_budget: int = 512
    attention_backend: str = "sdpa"
    fast_ops: bool = False
    gpu_metadata: bool = True
    fused_norm_rope: bool = True
    fused_add_norm: bool = True
    compile_prefill: bool = False
    cuda_graph: bool = False
    async_decode: bool = False
    max_completed_requests: int = 128
    prefix_backend: str = "none"
    gpu_memory_utilization: float = 0.9
    memory_reserve_mb: float = 512
    kv_policy: str = "reserved"
    capacity_action: str = "preempt"
    max_wait_seconds: float | None = None
    request_timeout_seconds: float | None = None
    moe_decode_backend: str = "auto"
    experimental_fp8: bool = False

    def __post_init__(self):
        for name in (
            "context_length",
            "block_size",
            "max_batch_size",
            "token_budget",
            "max_completed_requests",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        validate_capacity_options(
            self.num_blocks,
            self.gpu_memory_utilization,
            self.memory_reserve_mb,
            self.kv_policy,
            self.capacity_action,
            self.max_wait_seconds,
            self.request_timeout_seconds,
        )
        if self.prefix_backend not in {"none", "hash", "radix"}:
            raise ValueError("prefix_backend must be none, hash or radix")
        if self.attention_backend not in ("sdpa", "flash"):
            raise ValueError("attention_backend must be sdpa or flash")
        if self.moe_decode_backend not in {"auto", "torch", "triton"}:
            raise ValueError("moe_decode_backend must be auto, torch or triton")
        if self.experimental_fp8 and self.fast_ops:
            raise ValueError("experimental FP8 cannot be combined with shared fast ops")
        if self.compile_prefill and self.attention_backend != "flash":
            raise ValueError("compiled prefill requires paged FlashAttention")
        if self.cuda_graph and self.attention_backend != "flash":
            raise ValueError("CUDA Graph requires paged FlashAttention")
        if self.attention_backend == "flash" and self.block_size % 256:
            raise ValueError("paged FlashAttention requires block_size divisible by 256")


@dataclass
class RuntimeRequest:
    request_id: str
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    temperature: float = 0.0
    ignore_eos: bool = False
    generated_ids: list[int] = field(default_factory=list)
    cached_tokens: int = 0
    submitted_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    finished_at: float | None = None
    finish_reason: str | None = None
    error: str | None = None
    priority: int = 0
    prefix_hit_tokens: int = 0
    prefill_end: int = 0
    recompute_until: int = 0
    preemptions: int = 0
    admitted_once: bool = False
    deadline: float | None = None
    max_wait_seconds: float | None = None
    queued_at: float = field(default_factory=time.perf_counter)
    waiting_seconds: float = 0.0
    sampling_params: SamplingParams | None = None
    generator: torch.Generator | None = None
    recurrent_slot: int | None = None

    @property
    def input_ids(self):
        return self.prompt_ids + tuple(self.generated_ids)

    @property
    def finished(self):
        return self.finish_reason is not None


@dataclass
class _Ticket:
    requests: list[RuntimeRequest]
    gpu_ids: torch.Tensor
    cpu_ids: torch.Tensor
    ready: torch.cuda.Event


class SingleGPURuntime:
    """Executes validated scheduling plans and owns physical KV lifetime.

    A CPU Scheduler selects admission, token budgets and execution batches.
    The direct ``step()`` convenience API uses that same scheduling contract.
    ``requests`` contains live work only; terminal result retention is bounded by
    ``max_completed_requests``. Callers may keep returned RuntimeRequest objects.
    """

    def __init__(self, runner: ModelRunner, config: RuntimeConfig | None = None):
        config = config or RuntimeConfig()
        adapter = runner.native_adapter()
        adapter.validate_config(runner.config)
        adapter.validate_runtime(config)
        self.moe_decode_backend = adapter.resolve_decode_backend(
            runner.config, runner.device, backend=config.moe_decode_backend,
            cuda_graph=config.cuda_graph,
            distributed=runner.parallel_state is not None and runner.parallel_state.is_distributed,
        )
        runner._require_loaded()
        self.runner = runner
        self.config = config
        self.device = runner.device
        self._closed = False
        self._runtime_id = uuid4().hex
        self._state_version = 0
        self._standalone_scheduler = Scheduler()
        if config.context_length > runner.config.max_position_embeddings:
            raise ValueError("context_length exceeds model maximum")
        if (
            config.cuda_graph or config.async_decode or config.fast_ops
        ) and self.device.type != "cuda":
            raise ValueError("graph, async decode and fast ops require CUDA")
        if config.attention_backend == "flash":
            if self.device.type != "cuda":
                raise ValueError("FlashAttention requires CUDA")
            import flash_attn  # noqa: F401

            if next(runner.model.parameters()).dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("FlashAttention requires float16 or bfloat16")
        if config.fast_ops:
            import flashinfer  # noqa: F401
        self.model: NativeModel = adapter.build_execution(
            runner.model, runner.config, runner.parallel_state,
            ExecutionOptions(
                context_length=config.context_length,
                attention_backend=config.attention_backend,
                fast_ops=config.fast_ops,
                fused_norm_rope=config.fused_norm_rope,
                fused_add_norm=config.fused_add_norm,
                moe_decode_backend=self.moe_decode_backend,
                experimental_fp8=config.experimental_fp8,
            ),
        )
        self._graph_batch_limit = self.model.graph_batch_limit
        self._weight_shard = self.model.weight_shard
        self._recurrent = None
        self._forward_recurrent = None
        self._recurrent_decode = None
        scratch_slots = 0
        if hasattr(self.model, "recurrent_layout"):
            model: RecurrentModel = self.model
            if config.cuda_graph:
                scratch_slots = min(
                    config.max_batch_size, self._graph_batch_limit or config.max_batch_size,
                )
                self._recurrent_decode = model.forward_decode
            recurrent_layout = model.recurrent_layout()
            snapshots = (
                snapshot_capacity(recurrent_layout, model.weight_dtype)
                if config.prefix_backend != "none" else 0
            )
            self._recurrent = RecurrentStatePool(
                recurrent_layout, config.max_batch_size, snapshot_slots=snapshots,
                device=self.device, dtype=model.weight_dtype, scratch_slots=scratch_slots,
            )
            model.bind_recurrent_state(self._recurrent)
            self._forward_recurrent = model.forward_recurrent
        layout = self.model.cache_layout(config.block_size)
        model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        if config.num_blocks is None and self.device.type != "cuda":
            raise ValueError("automatic KV capacity requires CUDA; set num_blocks on CPU")
        memory = {}
        if config.num_blocks is None:
            with torch.cuda.device(self.device):
                free, total = torch.cuda.mem_get_info(self.device)
            memory = {
                "total_bytes": total,
                "free_bytes": free,
                "allocated_bytes": torch.cuda.memory_allocated(self.device),
            }
        # Explicit headroom for temporary activations and graph private pools.
        # It is an estimate, not a guarantee against workload-specific CUDA OOM.
        reserve = int(config.memory_reserve_mb * 1024**2)
        if config.cuda_graph:
            reserve += 256 * 1024**2 + scratch_slots * layout.bytes_per_block
        try:
            self.capacity = estimate_capacity(
                bytes_per_block=layout.bytes_per_block,
                num_blocks=config.num_blocks,
                utilization=config.gpu_memory_utilization,
                reserve_bytes=reserve,
                model_bytes=model_bytes,
                **memory,
            )
        except MemoryError:
            if self._weight_shard is None:
                raise
            self.capacity = None
        if self._weight_shard is not None and config.num_blocks is None:
            state = self._weight_shard
            blocks = torch.tensor(
                self.capacity.num_blocks if self.capacity is not None else 0, device=self.device
            )
            comm = Communicator(state)
            if state.tp_size > 1:
                comm.all_reduce(blocks, op=dist.ReduceOp.MIN, group=state.tensor_group)
            if state.pp_size > 1:
                comm.all_reduce(blocks, op=dist.ReduceOp.MIN, group=state.pipeline_group)
            common_blocks = blocks.item()
            if common_blocks < 1:
                raise MemoryError("at least one model rank cannot allocate a KV block")
            self.capacity = replace(self.capacity, num_blocks=common_blocks)
        config = replace(config, num_blocks=self.capacity.num_blocks)
        self.config = config
        self.pool = PagedKVCache(
            layout,
            config.num_blocks,
            device=self.device,
            dtype=self.model.weight_dtype,
            prefix_backend=config.prefix_backend,
            scratch_blocks=scratch_slots,
            recurrent=self._recurrent if config.prefix_backend != "none" else None,
        )
        prefix = self.pool.prefix
        self._hybrid_prefix = prefix if isinstance(prefix, HybridPrefixCache) else None
        self.model.bind_cache(self.pool)
        self.prefill_forward = (
            self.model.compile_prefill() if config.compile_prefill
            else (self._forward_recurrent or self.model)
        )
        self.requests: dict[str, RuntimeRequest] = {}
        self._completed: OrderedDict[str, RuntimeRequest] = OrderedDict()
        self._request_ids = request_counter(1)
        self.waiting: deque[RuntimeRequest] = deque()
        self.active: list[RuntimeRequest] = []
        self._reserved = 0
        self._graphs = {}
        self._decode_metadata = None
        self._device_samples = None
        self._pending: _Ticket | None = None
        self._copy_stream = torch.cuda.Stream(device=self.device) if config.async_decode else None
        self.stats = {
            "prefix_queries": 0,
            "prefix_query_tokens": 0,
            "prefix_hit_tokens": 0,
            "saved_prefill_tokens": 0,
            "prefill_tokens": 0,
            "decode_tokens": 0,
            "graph_replays": 0,
            "graph_captures": 0,
            "graph_eager_fallbacks": 0,
            "gpu_metadata_updates": 0,
            "metadata_rebuilds": 0,
            "graph_metadata_direct_replays": 0,
            "lookahead_steps": 0,
            "max_active": 0,
            "compiled_prefills": 0,
            "scheduled_steps": 0,
            "preemptions": 0,
            "resumed_requests": 0,
            "recomputed_tokens": 0,
            "recompute_cache_hit_tokens": 0,
            "timed_out_requests": 0,
            "rejected_requests": 0,
            "kv_high_water_blocks": 0,
            "kv_released_references": 0,
            "queue_wait_seconds": 0.0,
            "max_queue_wait_seconds": 0.0,
        }
        self.eos = runner.eos_token_ids()

    def _pages(self, request):
        return math.ceil(
            (len(request.prompt_ids) + request.max_new_tokens) / self.config.block_size
        )

    def add_request(
        self,
        token_ids,
        *,
        max_new_tokens=None,
        temperature=None,
        ignore_eos=None,
        sampling_params=None,
        request_id=None,
        priority=0,
        deadline=None,
        max_wait_seconds=None,
        submitted_at=None,
    ):
        if self._closed:
            raise RuntimeError("runtime is closed")
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        if sampling_params is None and max_new_tokens is None:
            max_new_tokens = 32
        params = resolve_sampling(
            sampling_params,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            ignore_eos=ignore_eos,
        )
        max_new_tokens, temperature, ignore_eos = (
            params.max_new_tokens,
            params.temperature,
            params.ignore_eos,
        )
        ids = tuple(token_ids)
        if not ids or max_new_tokens <= 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError(
                "non-empty prompt, positive output length and finite temperature required"
            )
        vocab_size = self.runner.config.vocab_size
        if any(not isinstance(i, int) or i < 0 or i >= vocab_size for i in ids):
            raise ValueError("prompt token is outside model vocabulary")
        if len(ids) + max_new_tokens > self.config.context_length:
            raise ValueError("prompt and output exceed context_length")
        name = request_id if request_id is not None else f"runtime-{next(self._request_ids)}"
        if name in self.requests or name in self._completed:
            raise ValueError("duplicate request_id")
        now = time.perf_counter()
        submitted = now if submitted_at is None else submitted_at
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be finite")
        wait_limit = (
            max_wait_seconds if max_wait_seconds is not None else self.config.max_wait_seconds
        )
        if wait_limit is not None and (not math.isfinite(wait_limit) or wait_limit <= 0):
            raise ValueError("max_wait_seconds must be finite and positive")
        if self.config.request_timeout_seconds is not None:
            default_deadline = submitted + self.config.request_timeout_seconds
            deadline = min(deadline, default_deadline) if deadline is not None else default_deadline
        request = RuntimeRequest(
            name,
            ids,
            max_new_tokens,
            temperature,
            ignore_eos,
            priority=priority,
            submitted_at=submitted,
            queued_at=submitted,
            prefill_end=len(ids),
            deadline=deadline,
            max_wait_seconds=wait_limit,
            sampling_params=params,
            generator=(
                torch.Generator(device=self.device).manual_seed(params.seed)
                if params.seed is not None
                else None
            ),
        )
        if self._pages(request) > self.config.num_blocks:
            self.stats["rejected_requests"] += 1
            raise KVCapacityError("request exceeds total KV page capacity")
        self.requests[name] = request
        self.waiting.append(request)
        self._state_version += 1
        return request

    def has_unfinished(self):
        return bool(self.waiting or self.active or self._pending)

    def scheduling_snapshot(self) -> SchedulingSnapshot:
        """Return CPU metadata only; no token tensors or CUDA synchronization."""
        now = time.perf_counter()

        def describe(request, *, waiting=False):
            refs = self.pool.prefix.match(request.prompt_ids) if waiting else ()
            cached = len(refs) * self.config.block_size if waiting else request.cached_tokens
            allocated = len(refs) if waiting else self.pool.allocated_blocks(request.request_id)
            expired = (
                "deadline" if request.deadline is not None and now >= request.deadline else None
            )
            if (
                waiting
                and request.max_wait_seconds is not None
                and (request.waiting_seconds + now - request.queued_at >= request.max_wait_seconds)
            ):
                expired = "max_wait_seconds"
            return RequestState(
                request.request_id,
                request.prefill_end,
                request.max_new_tokens,
                cached,
                len(request.generated_ids),
                allocated,
                request.priority,
                request.temperature,
                refs,
                tuple(bid for bid, _ in refs)
                if waiting
                else (self.pool.table(request.request_id) if allocated else ()),
                len(request.prompt_ids),
                expired,
                prefill_checkpoint=(
                    (len(request.prompt_ids) - 1) // self.config.block_size * self.config.block_size
                    if self._hybrid_prefix is not None else 0
                ),
            )

        config = self.config
        return SchedulingSnapshot(
            self._runtime_id,
            self._state_version,
            SchedulingLimits(
                config.context_length,
                config.block_size,
                config.num_blocks,
                config.max_batch_size,
                config.token_budget,
                config.kv_policy,
                config.capacity_action,
            ),
            active=tuple(describe(r) for r in self.active),
            waiting=tuple(describe(r, waiting=True) for r in self.waiting),
            reserved_blocks=self._reserved,
            free_blocks=self.pool.available_blocks,
            pending_ids=tuple(r.request_id for r in self._pending.requests)
            if self._pending
            else (),
            async_decode=config.async_decode,
            evictable_blocks=self.pool.manager.evictable_blocks,
        )

    def _apply_admissions(self, plan):
        for admission in plan.admissions:
            request = self.requests[admission.request_id]
            self.pool.attach_prefix(request.request_id, admission.prefix_blocks)
            if self._recurrent is not None:
                restore = self._hybrid_prefix is not None and bool(admission.prefix_blocks)
                request.recurrent_slot = self._recurrent.acquire(request.request_id, zero=not restore)
                if restore:
                    self._hybrid_prefix.restore(admission.prefix_blocks, request.recurrent_slot)
            request.cached_tokens = admission.cached_tokens
            request.prefix_hit_tokens = admission.cached_tokens
            elapsed = time.perf_counter() - request.queued_at
            request.waiting_seconds += elapsed
            self.stats["queue_wait_seconds"] += elapsed
            self.stats["max_queue_wait_seconds"] = max(
                self.stats["max_queue_wait_seconds"], request.waiting_seconds
            )
            if request.admitted_once:
                self.stats["resumed_requests"] += 1
                self.stats["recompute_cache_hit_tokens"] += min(
                    admission.cached_tokens, request.recompute_until
                )
            self.stats["prefix_queries"] += 1
            self.stats["prefix_query_tokens"] += len(request.prompt_ids)
            request.admitted_once = True
            self.stats["prefix_hit_tokens"] += admission.cached_tokens
            self.stats["saved_prefill_tokens"] += admission.cached_tokens
            self.waiting.remove(request)
            self.active.append(request)
            self._reserved += admission.reserved_blocks
        self.stats["max_active"] = max(self.stats["max_active"], len(self.active))

    def _retire(self, req, reason):
        if req.finished:
            return
        self._state_version += 1
        self._decode_metadata = None
        self._device_samples = None
        req.finish_reason = reason
        req.finished_at = time.perf_counter()
        self.stats["kv_released_references"] += self.pool.allocated_blocks(req.request_id)
        self._release_cache(req)
        if req in self.active:
            self.active.remove(req)
            self._reserved -= self._pages(req) if self.config.kv_policy == "reserved" else 0
        if req in self.waiting:
            elapsed = time.perf_counter() - req.queued_at
            req.waiting_seconds += elapsed
            self.stats["queue_wait_seconds"] += elapsed
            self.stats["max_queue_wait_seconds"] = max(
                self.stats["max_queue_wait_seconds"], req.waiting_seconds
            )
            self.waiting.remove(req)
        self.requests.pop(req.request_id, None)
        self._observe_pages()
        self._completed[req.request_id] = req
        while len(self._completed) > self.config.max_completed_requests:
            self._completed.popitem(last=False)

    def _apply_terminations(self, plan):
        for terminal in plan.terminations:
            request = self.requests[terminal.request_id]
            request.error = (
                "request deadline or maximum queue wait exceeded"
                if terminal.reason == "timeout"
                else "KV capacity admission rejected"
            )
            self.stats[
                "timed_out_requests" if terminal.reason == "timeout" else "rejected_requests"
            ] += 1
            self._retire(request, terminal.reason)

    def _release_cache(self, req):
        self.pool.release(req.request_id)
        if self._recurrent is not None:
            self._recurrent.release(req.request_id)
            req.recurrent_slot = None

    def _preempt(self, request_id):
        self._decode_metadata = None
        self._device_samples = None
        req = self.requests[request_id]
        self.stats["kv_released_references"] += self.pool.allocated_blocks(request_id)
        self._release_cache(req)
        self.active.remove(req)
        req.recompute_until = max(req.recompute_until, req.cached_tokens)
        req.cached_tokens = 0
        req.prefill_end = len(req.prompt_ids) + len(req.generated_ids)
        req.preemptions += 1
        req.queued_at = time.perf_counter()
        self.waiting.append(req)
        self.stats["preemptions"] += 1

    def _observe_pages(self):
        used = self.config.num_blocks - self.pool.available_blocks
        self.stats["kv_high_water_blocks"] = max(self.stats["kv_high_water_blocks"], used)
        if self.config.kv_policy == "dynamic":
            self._reserved = used

    def forget(self, request_id):
        """Release a retained terminal result without retaining tombstones."""
        if request_id in self.requests:
            raise ValueError("cannot forget an unfinished request")
        self._completed.pop(request_id, None)

    def cancel(self, request_id):
        req = self.requests.get(request_id)
        if req is None:
            if request_id in self._completed:
                return
            raise KeyError(request_id)
        if self._pending:
            self._pending.ready.synchronize()
        self._retire(req, "cancelled")
        if self._pending and all(r.finished for r in self._pending.requests):
            self._pending = None

    def _can_replay_decode_graph(self, batch_size):
        return self.config.cuda_graph and (
            self._graph_batch_limit is None or batch_size <= self._graph_batch_limit
        )

    def _metadata(self, seqs, counts, gpu_ids=None):
        stable = (
            self.config.gpu_metadata
            and self._can_replay_decode_graph(len(seqs))
            and self.device.type == "cuda"
            and self.config.attention_backend == "flash"
            and all(
                count == 1 and req.cached_tokens >= req.prefill_end
                for req, count in zip(seqs, counts)
            )
        )
        if stable:
            signature = tuple(
                (r.request_id, self.pool.reserve(r.request_id, r.cached_tokens + 1)) for r in seqs
            )
            starts = tuple(r.cached_tokens for r in seqs)
            previous = self._decode_metadata
            source = gpu_ids
            if source is None and self._device_samples is not None:
                ids, samples = self._device_samples
                if ids == tuple(r.request_id for r in seqs):
                    source = samples
            if previous is not None and previous[:2] == (signature, starts) and source is not None:
                from mango.compute.fused import advance_decode

                tensors = previous[2]
                advance_decode(tensors, source, self.config.block_size)
                ends = tuple(p + 1 for p in starts)
                self._decode_metadata = (signature, ends, tensors)
                self.stats["gpu_metadata_updates"] += 1
                self._observe_pages()
                return tensors, 1, max(ends)
        else:
            self._decode_metadata = None
        self.stats["metadata_rebuilds"] += 1
        ids, positions, slots, tables, lengths, cu = [], [], [], [], [], [0]
        width = math.ceil(self.config.context_length / self.config.block_size)
        for req, count in zip(seqs, counts):
            end = req.cached_tokens + count
            blocks = self.pool.reserve(req.request_id, end)
            tables.append(list(blocks) + [0] * (width - len(blocks)))
            positions.extend(range(req.cached_tokens, end))
            slots.extend(
                blocks[p // self.config.block_size] * self.config.block_size
                + p % self.config.block_size
                for p in range(req.cached_tokens, end)
            )
            if req.cached_tokens < req.prefill_end:
                # During recovery, historical outputs are forced inputs. Never
                # feed a newly sampled token in place of retained history.
                ids.extend(req.input_ids[req.cached_tokens : end])
            else:
                ids.append(req.generated_ids[-1] if gpu_ids is None else 0)
            lengths.append(end)
            cu.append(cu[-1] + count)
        tensors = tuple(
            torch.tensor(value, dtype=dtype, device=self.device)
            for value, dtype in (
                (ids, torch.long),
                (positions, torch.long),
                (slots, torch.long),
                (tables, torch.int32),
                (lengths, torch.int32),
                (cu, torch.int32),
            )
        )
        if gpu_ids is not None:
            tensors[0].copy_(gpu_ids)
        if stable:
            self._decode_metadata = (signature, tuple(lengths), tensors)
        self._observe_pages()
        return tensors, max(counts), max(lengths)

    def _sample(self, logits, seqs):
        state = self._weight_shard
        if state is None:
            return sample_batch(logits, seqs)
        last_stage = state.pipeline_rank == state.pp_size - 1
        if last_stage and state.tensor_rank == 0:
            tokens = sample_batch(logits, seqs)
        else:
            tokens = torch.empty(len(seqs), dtype=torch.long, device=self.device)
        comm = Communicator(state)
        if last_stage and state.tp_size > 1:
            comm.broadcast(tokens, src=state.rank - state.tensor_rank, group=state.tensor_group)
        if state.pp_size > 1:
            source = state.rank + (state.pp_size - 1 - state.pipeline_rank) * state.tp_size
            comm.broadcast(tokens, src=source, group=state.pipeline_group)
        return tokens

    def _decode_graph(self, tensors, max_key, *, state_slots=None):
        batch = tensors[0].numel()
        if batch not in self._graphs:
            static = tuple(t.clone() for t in tensors)
            static_state = None
            if state_slots is not None:
                # Capture against inaccessible slots and pages. Warmup advances
                # recurrent state, so it cannot run against an active request.
                scratch_pages = torch.arange(batch, device=self.device) + self.config.num_blocks
                static[0].zero_()
                static[1].zero_()
                static[2].copy_(scratch_pages * self.config.block_size)
                static[3].zero_()
                static[3][:, 0].copy_(scratch_pages)
                static[4].fill_(1)
                start = self._recurrent.capacity
                self._recurrent.conv[:, start:start + batch].zero_()
                self._recurrent.recurrent[:, start:start + batch].zero_()
                static_state = torch.arange(start, start + batch, device=self.device)

            def forward():
                if static_state is None:
                    hidden = self.model(*static, False, 1, self.config.context_length)
                else:
                    hidden = self._recurrent_decode(
                        *static, static_state, self.config.context_length,
                    )
                return self.model.logits(hidden)

            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    forward()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = forward()
            self._graphs[batch] = (graph, static, output, static_state, None)
            self.stats["graph_captures"] += 1
        graph, static, output, static_state, previous_slots = self._graphs[batch]
        if static is tensors:
            self.stats["graph_metadata_direct_replays"] += 1
        else:
            for dst, src in zip(static, tensors):
                dst.copy_(src)
            # Future stable steps update the graph-owned metadata on the same stream.
            if self._decode_metadata is not None and self._decode_metadata[2] is tensors:
                signature, ends, _ = self._decode_metadata
                self._decode_metadata = (signature, ends, static)
        if static_state is not None and state_slots != previous_slots:
            static_state.copy_(torch.tensor(state_slots, device=self.device))
            self._graphs[batch] = (graph, static, output, static_state, state_slots)
        graph.replay()
        self.stats["graph_replays"] += 1
        return output

    def _execute(self, seqs, counts, *, prefill, gpu_ids=None):
        tensors, max_query, max_key = self._metadata(seqs, counts, gpu_ids)
        # Historical tokens and unfinished Prefill chunks are inputs only.
        # Checkpoint cuts and preemption must not advance the request's RNG.
        emit_rows = None
        if self._recurrent is not None and (
            prefill or any(req.cached_tokens < req.prefill_end for req in seqs)
        ):
            ready = [i for i, (req, count) in enumerate(zip(seqs, counts))
                     if req.cached_tokens + count >= req.prefill_end]
            if len(ready) != len(seqs):
                emit_rows = ready
        if not prefill and self._can_replay_decode_graph(len(seqs)):
            if self._recurrent_decode is None:
                logits = self._decode_graph(tensors, max_key)
            else:
                logits = self._decode_graph(
                    tensors, max_key, state_slots=tuple(req.recurrent_slot for req in seqs),
                )
        else:
            if not prefill and self.config.cuda_graph:
                self.stats["graph_eager_fallbacks"] += 1
            forward = self.prefill_forward if prefill else self.model
            if self._forward_recurrent is None:
                hidden = forward(*tensors, prefill, max_query, max_key)
            else:
                recurrent_forward = self.prefill_forward if prefill else self._forward_recurrent
                hidden = recurrent_forward(
                    *tensors, prefill, max_query, max_key,
                    state_slots=tuple(req.recurrent_slot for req in seqs), counts=tuple(counts),
                )
            if emit_rows != []:
                last = tensors[-1][1:].long() - 1
                if emit_rows is not None:
                    last = last[emit_rows]
                logits = self.model.logits(hidden[last])
        for req, count in zip(seqs, counts):
            self.stats["recomputed_tokens"] += max(
                0, min(req.cached_tokens + count, req.recompute_until) - req.cached_tokens
            )
            req.cached_tokens += count
        self.stats["prefill_tokens" if prefill else "decode_tokens"] += sum(counts)
        if prefill and self.config.compile_prefill:
            self.stats["compiled_prefills"] += 1
        if emit_rows is None:
            samples = self._sample(logits, seqs)
        elif emit_rows:
            if not prefill and self._can_replay_decode_graph(len(seqs)):
                logits = logits[emit_rows]
            sampled = self._sample(logits, [seqs[i] for i in emit_rows])
            samples = sampled.new_zeros(len(seqs))
            samples[emit_rows] = sampled
        else:
            samples = torch.zeros(len(seqs), dtype=torch.long)
        if self.config.gpu_metadata and self.config.cuda_graph:
            self._device_samples = (
                (tuple(r.request_id for r in seqs), samples) if emit_rows is None else None
            )
        if prefill and self.config.prefix_backend != "none":
            for req in seqs:
                table = self.pool.table(req.request_id)
                if self._hybrid_prefix is not None:
                    self._hybrid_prefix.publish(
                        req.prompt_ids, table, req.cached_tokens, req.recurrent_slot,
                    )
                else:
                    self.pool.prefix.publish(req.prompt_ids, table, req.cached_tokens)
        return samples

    def _consume(self, seqs, tokens):
        emitted = []
        for req, token in zip(seqs, tokens):
            if req.finished or req.cached_tokens < req.prefill_end:
                continue
            if req.first_token_at is None:
                req.first_token_at = time.perf_counter()
            req.generated_ids.append(int(token))
            emitted.append((req.request_id, int(token)))
            if not req.ignore_eos and token in self.eos:
                self._retire(req, "eos")
            elif len(req.generated_ids) >= req.max_new_tokens:
                self._retire(req, "length")
        return emitted

    def _submit_decode(self, seqs, gpu_ids=None):
        tokens = self._execute(seqs, [1] * len(seqs), prefill=False, gpu_ids=gpu_ids).clone()
        cpu = torch.empty(len(seqs), dtype=torch.long, pin_memory=True)
        self._copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._copy_stream):
            cpu.copy_(tokens, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        tokens.record_stream(self._copy_stream)
        return _Ticket(list(seqs), tokens, cpu, event)

    def step(self):
        """Standalone convenience loop using the same CPU scheduling policy."""
        plan = self._standalone_scheduler.schedule(self.scheduling_snapshot())
        return self.execute(plan)

    @torch.inference_mode()
    def execute(self, plan: SchedulePlan):
        if self._closed:
            raise RuntimeError("runtime is closed")
        # Invalid/stale plans do not mutate requests, allocate pages or run kernels.
        validate_plan(plan, self.scheduling_snapshot())
        self._state_version += 1
        try:
            self.stats["scheduled_steps"] += 1
            if plan.resolve_pending:
                previous = self._pending
                ahead = None
                if plan.batches:
                    ahead = self._submit_decode(previous.requests, previous.gpu_ids)
                    self.stats["lookahead_steps"] += 1
                previous.ready.synchronize()
                # Deadline decisions apply after fencing, before consuming a
                # pending final token that would otherwise hide the timeout.
                self._apply_terminations(plan)
                ids = previous.cpu_ids.tolist()
                terminal = any(
                    not r.finished
                    and (
                        t in self.eos
                        and not r.ignore_eos
                        or len(r.generated_ids) + 1 >= r.max_new_tokens
                    )
                    for r, t in zip(previous.requests, ids)
                )
                if terminal and ahead:
                    ahead.ready.synchronize()
                emitted = self._consume(previous.requests, ids)
                self._pending = (
                    ahead if ahead and any(not r.finished for r in ahead.requests) else None
                )
                return emitted
            self._apply_terminations(plan)
            for request_id in plan.preemptions:
                self._preempt(request_id)
            self._apply_admissions(plan)
            emitted = []
            for batch in plan.batches:
                requests = [self.requests[item.request_id] for item in batch.requests]
                counts = [item.num_tokens for item in batch.requests]
                if plan.async_decode:
                    self._pending = self._submit_decode(requests)
                else:
                    samples = self._execute(requests, counts, prefill=batch.phase == "prefill")
                    emitted.extend(self._consume(requests, samples.tolist()))
            self._observe_pages()
            return emitted
        except Exception as exc:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            for req in list(self.active) + list(self.waiting):
                req.error = str(exc)
                self._retire(req, "failed")
            self.waiting.clear()
            self._pending = None
            raise

    def clear_prefix_cache(self):
        """Invalidate indexed prefixes, preserving pages held by live requests."""
        if self._pending:
            self._pending.ready.synchronize()
        self.pool.prefix.clear()
        self._state_version += 1

    def run(self):
        requests = list(self.requests.values())
        while self.has_unfinished():
            self.step()
        return requests

    def close(self):
        if self._closed:
            return
        if self._pending:
            self._pending.ready.synchronize()
            self._pending = None
        for req in list(self.active) + list(self.waiting):
            self._retire(req, "cancelled")
        self.waiting.clear()
        self.pool.prefix.clear()
        self._graphs.clear()
        self._decode_metadata = None
        self._device_samples = None
        self._completed.clear()
        self.prefill_forward = None
        self._closed = True
