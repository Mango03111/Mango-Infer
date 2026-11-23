# Development workflow

Mango-Infer currently targets Python 3.12. The repository can be checked
without installing the package because the test commands set `PYTHONPATH` to
the repository root.

The active development roadmap is [ROADMAP.md](ROADMAP.md). The previous
stage-by-stage plan is preserved in [ROADMAP_ARCHIVE.md](ROADMAP_ARCHIVE.md).
The multi-contributor process is documented in
[contribution-workflow.md](contribution-workflow.md).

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

## Stage delivery

Each stage uses a separate feature branch and a Draft PR. Before review, amend or
squash development work into one final feature commit relative to `master`. Merge
the PR using squash merge, or fast-forward an already squashed single-commit
branch, so that the stage adds exactly one commit to `master`. Keep the roadmap
progress and the PR-numbered feature/benchmark record in that same commit; the PR
provides the final commit index.
