"""Distributed execution errors."""


class DistributedExecutionError(RuntimeError):
    """Base error for process-group and parallel execution failures."""


class TopologyError(DistributedExecutionError, ValueError):
    """Raised when a parallel topology cannot be constructed."""
