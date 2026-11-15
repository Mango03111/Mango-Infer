# PR #10 execution measurements

See the [complete decision log and tables](../../../docs/development/pull_requests/0010-gpu-execution.md).

| File | Purpose |
|---|---|
| `before-execution.json` | Clean baseline `2950cad`; 36 groups, five timed trials per group |
| `after-execution.json` | Final execution sources; same 36 groups and script |
| `comparison.json` | Checked output, timing, actual work and terminal resources; before/after medians |
| `ablation-no_*.json` | Three independent single-feature ablations, 18 groups each |
| `ablation-summary.json` | Provenance and work checks; enabled versus disabled throughput |
| `lifecycle-graph.json`, `lifecycle-combined.json` | 100 requests per mode; bounded history, KV reclamation and allocation snapshots |
| `cli-smoke.json` | Separate-process combined execution with 32 generated tokens |
| `validation.json`, `cpu-tests.txt`, `gpu-tests.txt` | Source fingerprint, validation scope and full test summaries |

There are 630 timed trials across baseline, after and ablations; cold and warmup
trials are excluded from medians. Baseline uses the identical external copy of
`benchmarks/end_to_end/execution.py` in a clean checkout. After and ablation
records retain their original bootstrap revision and dirty flag. Their
`source_sha256` hashes each sorted `mango/*.py` relative path plus file bytes;
this fingerprint was checked against the final source content. Raw revision
fields were not rewritten after amending the final commit.

Timing is local end-to-end Engine execution, without network serving. Cold trial
and capture costs retain disk JIT caches; later workloads reuse existing graphs.
Allocated tensor memory is distinct from allocator reserved memory. Lifecycle
checks use 8 KV blocks; formal performance runs use 64. The detailed record
includes all shapes, negative results and candidates not adopted.
