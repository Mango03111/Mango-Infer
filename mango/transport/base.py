"""Transport backend protocol and common transfer state."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from mango.kv.metadata import KVTransferMetadata


class TransferStatus(StrEnum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(slots=True)
class TransferHandle:
    transfer_id: str
    metadata: KVTransferMetadata
    status: TransferStatus = TransferStatus.QUEUED
    error: str | None = None


@dataclass(frozen=True, slots=True)
class TransferEstimate:
    latency_us: float
    bandwidth_gbps: float


class KVTransport(ABC):
    """Asynchronous KV transfer interface shared by all backends."""

    @abstractmethod
    def submit(self, metadata: KVTransferMetadata) -> TransferHandle:
        raise NotImplementedError

    @abstractmethod
    def poll(self, handle: TransferHandle) -> TransferStatus:
        raise NotImplementedError

    @abstractmethod
    def wait(self, handle: TransferHandle) -> TransferStatus:
        raise NotImplementedError

    @abstractmethod
    def cancel(self, handle: TransferHandle) -> bool:
        raise NotImplementedError

    @abstractmethod
    def estimate(self, metadata: KVTransferMetadata) -> TransferEstimate:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError
