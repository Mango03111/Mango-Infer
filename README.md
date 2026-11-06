# Mango-Infer

Mango-Infer is a research inference framework for prefill/decode disaggregation,
KV-cache movement, and data-center optical-network scheduling.

The repository is being built incrementally from a single-card Qwen3 baseline.
See [ARCHITECTURE_PLAN.md](ARCHITECTURE_PLAN.md) for the architecture and
development phases.

## Development

The supported development interpreter is Python 3.12. A local environment can
run the package directly from the repository:

```bash
python -m mango.entrypoints.cli --help
```

Run the Phase 0 checks with:

```bash
PYTHONPATH=. python -m pytest
PYTHONPATH=. python -m compileall -q mango tests
```

Development conventions are documented in
[`docs/development/README.md`](docs/development/README.md).
