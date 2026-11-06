from mango.kv import KVLayout, KVTransferMetadata
from mango.transport import LocalKVTransport, TransferStatus


def test_local_transport_completes_transfer() -> None:
    metadata = KVTransferMetadata(
        request_id="req-1",
        block_ids=(0, 1),
        source="gpu:0",
        destination="gpu:1",
        bytes=KVLayout(1, 1, 8).bytes_per_block * 2,
    )
    transport = LocalKVTransport()
    handle = transport.submit(metadata)

    assert handle.status == TransferStatus.IN_PROGRESS
    assert transport.poll(handle) == TransferStatus.COMPLETED
    assert transport.wait(handle) == TransferStatus.COMPLETED
    assert transport.estimate(metadata).bandwidth_gbps == 100.0
    transport.close()


def test_local_transport_can_cancel_in_progress_transfer() -> None:
    metadata = KVTransferMetadata("req-1", (0,), "cpu", "gpu:0", 1024)
    transport = LocalKVTransport()
    handle = transport.submit(metadata)

    assert transport.cancel(handle)
    assert handle.status == TransferStatus.CANCELLED
    assert not transport.cancel(handle)
