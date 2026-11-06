# Development workflow

Mango-Infer currently targets Python 3.12. The repository can be checked
without installing the package because the test commands set `PYTHONPATH` to
the repository root.

```bash
PYTHONPATH=. python -m pytest
PYTHONPATH=. python -m compileall -q mango tests
PYTHONPATH=. python -m mango.entrypoints.cli --help
```

The first implementation phase keeps the control plane and transport APIs in
pure Python. CUDA kernels, distributed process groups, and external network
devices will be added only after these contracts have correctness coverage.

## Commit checks

Before each feature commit, run:

```bash
make check PYTHON=python
git diff --check
```

The local reference transport is intentionally deterministic. It models the
asynchronous API and transfer estimates, while completing transfers in-process.
