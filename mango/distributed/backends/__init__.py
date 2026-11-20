"""Distributed backend adapters."""

from mango.distributed.backends.torch_dist import destroy, initialize, is_available

__all__ = ["destroy", "initialize", "is_available"]
