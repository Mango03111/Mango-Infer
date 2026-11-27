"""Fixed request slots for recurrent layers, independent of token pages."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class RecurrentLayout:
    layers: int
    conv_channels: int
    conv_history: int
    value_heads: int
    key_dim: int
    value_dim: int


def snapshot_capacity(layout: RecurrentLayout, dtype: torch.dtype) -> int:
    """Keep the optional checkpoint pool small, with room for one large state."""
    slot_bytes = layout.layers * (
        layout.conv_history * layout.conv_channels * dtype.itemsize
        + layout.value_heads * layout.key_dim * layout.value_dim * torch.float32.itemsize
    )
    return max(1, min(16, (64 * 1024**2) // slot_bytes))


class RecurrentStatePool:
    def __init__(
        self, layout: RecurrentLayout, capacity: int, *, device, dtype, scratch_slots=0,
        snapshot_slots=0,
    ):
        self.capacity = capacity
        # The allocator only hands out the first capacity slots to requests.
        self.snapshot_start = capacity + scratch_slots
        self.snapshot_slots = snapshot_slots
        physical_slots = self.snapshot_start + snapshot_slots
        self.conv = torch.empty(
            (layout.layers, physical_slots, layout.conv_history, layout.conv_channels),
            device=device, dtype=dtype,
        )
        self.recurrent = torch.empty(
            (layout.layers, physical_slots, layout.value_heads, layout.key_dim, layout.value_dim),
            device=device, dtype=torch.float32,
        )
        self._free = list(reversed(range(capacity)))
        self._owners: dict[str, int] = {}

    def acquire(self, request_id: str, *, zero: bool = True) -> int:
        if request_id in self._owners or not self._free:
            raise RuntimeError("invalid recurrent state admission")
        slot = self._free.pop()
        # A recycled slot must be zero before the first token of its new owner.
        if zero:
            self.conv[:, slot].zero_()
            self.recurrent[:, slot].zero_()
        self._owners[request_id] = slot
        return slot

    def copy_slot(self, source: int, destination: int) -> None:
        self.conv[:, destination].copy_(self.conv[:, source])
        self.recurrent[:, destination].copy_(self.recurrent[:, source])

    @property
    def snapshot_bytes(self) -> int:
        return sum(t[:, self.snapshot_start:].nbytes for t in (self.conv, self.recurrent))

    def release(self, request_id: str) -> None:
        slot = self._owners.pop(request_id, None)
        if slot is not None:
            self._free.append(slot)

    @property
    def free_slots(self) -> int:
        return len(self._free)

    @property
    def nbytes(self) -> int:
        return self.conv.nbytes + self.recurrent.nbytes
