"""In-process reference transport used for correctness tests."""

from __future__ import annotations

from itertools import count

from mango.kv.metadata import KVTransferMetadata
from mango.transport.base import (
    KVTransport,
    TransferEstimate,
    TransferHandle,
    TransferStatus,
)


class LocalKVTransport(KVTransport):
    """Completes transfers in process while preserving async API semantics."""

    def __init__(self, bandwidth_gbps: float = 100.0, latency_us: float = 1.0) -> None:
        if bandwidth_gbps <= 0 or latency_us < 0:
            raise ValueError("bandwidth must be positive and latency must be non-negative")
        self._bandwidth_gbps = bandwidth_gbps
        self._latency_us = latency_us
        self._ids = count(1)
        self._closed = False

    def submit(self, metadata: KVTransferMetadata) -> TransferHandle:
        if self._closed:
            raise RuntimeError("transport is closed")
        handle = TransferHandle(f"local-{next(self._ids)}", metadata)
        handle.status = TransferStatus.IN_PROGRESS
        return handle

    def poll(self, handle: TransferHandle) -> TransferStatus:
        if handle.status == TransferStatus.IN_PROGRESS:
            handle.status = TransferStatus.COMPLETED
        return handle.status

    def wait(self, handle: TransferHandle) -> TransferStatus:
        return self.poll(handle)

    def cancel(self, handle: TransferHandle) -> bool:
        if handle.status in {TransferStatus.COMPLETED, TransferStatus.CANCELLED, TransferStatus.FAILED}:
            return False
        handle.status = TransferStatus.CANCELLED
        return True

    def estimate(self, metadata: KVTransferMetadata) -> TransferEstimate:
        transfer_us = metadata.bytes / (self._bandwidth_gbps * 1_000_000_000 / 8) * 1_000_000
        return TransferEstimate(self._latency_us + transfer_us, self._bandwidth_gbps)

    def close(self) -> None:
        self._closed = True
