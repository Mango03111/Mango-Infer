"""Compatibility entry points for distributed parallel state."""

from mango.distributed.process_group import (
    ParallelState,
    initialize_parallel_state,
    shutdown_parallel_state,
)

__all__ = ["ParallelState", "initialize_parallel_state", "shutdown_parallel_state"]
