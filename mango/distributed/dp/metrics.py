"""Reduce online replica metrics without summing ratios or rank identities."""

_METADATA = {
    "distributed_rank", "distributed_local_rank", "distributed_world_size",
    "tensor_parallel_rank", "pipeline_parallel_rank", "data_parallel_rank", "tensor_parallel_size",
    "pipeline_parallel_size", "data_parallel_size", "pipeline_first_layer", "pipeline_last_layer",
    "kv_usage_ratio", "kv_resident_usage_ratio", "prefix_hit_ratio",
}
_GAUGES = {
    "waiting_requests", "unfinished_requests", "worker_requests", "worker_unfinished",
    "retained_results", "runtime_retained_results", "model_parameter_bytes", "kv_auto_capacity",
    "prefix_cached_blocks", "prefix_evictable_blocks",
}


def aggregate_metrics(rows):
    totals = {}
    for row in rows:
        for name, value in row["engine"].items():
            if name in _METADATA:
                continue
            if not row["ready"] and (name in _GAUGES or (name.startswith("kv_") and name not in {
                "kv_high_water_blocks", "kv_released_references",
            })):
                continue
            if name in {
                "max_active", "max_queue_wait_seconds", "kv_high_water_blocks",
            }:
                totals[name] = max(totals.get(name, 0), value)
            else:
                totals[name] = totals.get(name, 0) + value
    blocks = totals.get("kv_total_blocks", 0)
    queries = totals.get("prefix_query_tokens", 0)
    totals.update(
        kv_usage_ratio=totals.get("kv_active_blocks", 0) / blocks if blocks else 0.0,
        kv_resident_usage_ratio=1 - totals.get("kv_free_blocks", 0) / blocks if blocks else 0.0,
        prefix_hit_ratio=totals.get("prefix_hit_tokens", 0) / queries if queries else 0.0,
        completed_requests=sum(row["completed_requests"] for row in rows),
        failed_requests=sum(row["failed_requests"] for row in rows),
        cancelled_requests=sum(row["cancelled_requests"] for row in rows),
        timed_out_requests=sum(row["timed_out_requests"] for row in rows),
        rejected_requests=sum(row["rejected_requests"] for row in rows),
        data_parallel_size=len(rows),
        dp_ready_replicas=sum(row["ready"] for row in rows),
        dp_inflight_requests=sum(row["inflight_requests"] for row in rows),
        dp_failed_requests=sum(row["failed_requests"] for row in rows),
        dp_replicas=rows,
    )
    return totals
