# Versioning hygiene: single-source package version

- **Date**: 2026-12-12
- **PR**: [#139](https://github.com/taitran501/ai-harness/pull/139)
- **Branch**: `chore/versioning-hygiene`
- **Status**: open
- **Commits**: `8f2dd39`

## Why

The repository had zero git tags and the version string "0.2.0" lived only in
`pyproject.toml`. `harness/__init__.py` defined no `__version__`, so
`harness/sync.py` read it through a `getattr(harness, "__version__", None)`
fallback that always resolved to `None`. There was no single source of truth
for the version and no way to cut a tagged release. This is roadmap item 1 from
`docs/plans/ml_harness_purge_and_debt_roadmap.md` §5.

## What changed

- **`harness/__init__.py`**: added `__version__ = "0.2.0"` as a module-level
  constant. It is a plain string assignment, so the package's lazy-import
  behaviour (PEP 562) is unaffected — no submodule is pulled in at import time.
- **`pyproject.toml`**: replaced the hard-coded `version = "0.2.0"` with
  `dynamic = ["version"]` plus
  `[tool.setuptools.dynamic] version = {attr = "harness.__version__"}`.

## Approach

Single source of truth: the package version lives in `harness.__version__` and
setuptools resolves it dynamically via the `attr` directive. For a simple
literal assignment setuptools uses static AST parsing, so no import of the
package is needed at build time. Distribution metadata and the package can no
longer drift apart. Tagging `v0.2.0` is deliberately deferred to the next
release cut — tagging is a release action, not a code change.

## Evidence

- `python -c "import harness; print(harness.__version__)"` → `0.2.0`.
- setuptools metadata build resolves `ai_harness-0.2.0.dist-info` with
  `Version: 0.2.0` (dynamic attr directive works).
- `ruff check harness/ tools/ tests/` — all checks passed.
- `python tools/run_tests.py` (full suite) — 1333 tests OK, 2 skipped
  (validates the rebased main + this change).

## Impact & follow-ups

- `harness/sync.py`'s `getattr(harness, "__version__", None)` now returns the
  real version instead of `None`.
- Follow-up: tag `v0.2.0` at the next release.
- Pre-existing (unrelated): setuptools >=77 deprecation warning for
  `project.license` as a TOML table — separate cleanup.
