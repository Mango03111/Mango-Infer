"""Distributed execution errors."""


class DistributedExecutionError(RuntimeError):
    """Base error for process-group and parallel execution failures."""


class TopologyError(DistributedExecutionError, ValueError):
    """Raised when a parallel topology cannot be constructed."""


class ReplicaUnavailable(DistributedExecutionError):
    """The selected online worker exited, or no online worker is healthy."""


class RequestCapacityExceeded(RuntimeError):
    """The online engine reached its configured request limit."""
