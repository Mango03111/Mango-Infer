# Phase 0 architecture

Phase 0 establishes the contracts that later CUDA and distributed backends will
implement.

## Request path

`Engine.submit()` creates a `Request` and places it in the FIFO `Scheduler`.
The scheduler owns lifecycle transitions; compute workers and PD coordinators
will consume the same explicit states rather than changing them implicitly.

```text
Engine → Scheduler → Request
                    ├── prefill
                    ├── KV ready / transfer
                    └── decode
```

## KV path

`KVManager` owns logical block metadata and prefix lookup. It does not own a
CUDA allocation. A future GPU pool can attach storage to a `KVBlock` without
changing request scheduling or transport code.

`KVTransport` receives `KVTransferMetadata` and returns a `TransferHandle`.
The local backend implements the same asynchronous lifecycle that CUDA IPC,
NCCL, RDMA, and optical-switch backends will later implement.

```text
KVManager → KVTransferMetadata → KVTransport
                                     └── LocalKVTransport (Phase 0)
```

## Extension rule

New implementations should depend on these contracts rather than importing a
concrete backend into the scheduler. This keeps single-card correctness tests
independent of CUDA availability and allows transport performance experiments
to be compared under one request and KV metadata model.
