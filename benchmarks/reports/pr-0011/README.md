# PR #11 sampling and streaming measurements

See the [complete implementation, contracts, review and results](../../../docs/development/pull_requests/0011-sampling-streaming.md).

| File | Purpose |
|---|---|
| `before-execution.json` | Clean preceding `ea07f01`, 36 groups / 180 timed trials; all existing optimizations enabled |
| `after-execution.json` | Final source, matching 36 groups / 180 timed trials |
| `streaming.json` | graph/combined, offline/stream/async/ASGI, greedy/filtered: 16 groups / 80 timed trials |
| `comparison.json` | Matched provenance, exact output/work, timing, median and resource checks |
| `interleaved-*.json` | Five representative workloads in actual before/after/after/before process order |
| `interleaved-summary.json` | Ten before and ten after trials per mode, 100 additional timed trials |
| `async-lifecycle.json` | 100 asynchronous requests alternating greedy and filtered policies, history and memory checks |
| `http-smoke.json` | Real localhost HTTP, concurrency and disconnected-request cancellation |
| `cli-smoke.json` | Two standalone CLI processes, complete JSON versus streaming JSONL |
| `cpu-tests.txt`, `gpu-tests.txt`, `validation.json` | Test summaries, final source identity and validation scope |
| `reproduce-*.py` | Local-environment diagnostic/lifecycle reproduction helpers |

There are 540 timed trials: 440 primary and 100 interleaved. Cold trials and
warmups are excluded. Before and after use the identical external copy of
`execution.py --variant all`; disabling preceding features is not a valid
baseline. The current checkout records its actual bootstrap commit and dirty
flag. The fingerprint of sorted relative `mango/*.py` paths plus file bytes is
verified against the final committed sources, without rewriting raw revision
fields after amending the commit.

Interface timing includes generation, decoding and consumer work. ASGI timing
is in-process and includes JSON/NDJSON; it excludes network transport. HTTP
smoke is a separate correctness check, not a serving-throughput benchmark.
Sampler filters are required functionality and have measured overhead; new
APIs are not presented as throughput optimizations. Negative measurements and
the complete first matrix remain visible alongside the interleaved results.

Lifecycle uses 8 KV blocks; main benchmark uses 64, and HTTP smoke uses 32.
Allocated tensor snapshots are not allocator-reserved or system total memory.
Reproduction helpers use the documented local model, GPU 2 and temporary
baseline checkout. Create that clean checkout before running the interleaved
helper; helpers are not additional production runtime code.
