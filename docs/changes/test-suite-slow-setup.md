# Test-suite slow setup: lean toolchain workspace copy

- **Date**: 2026-12-12
- **PR**: [#143](https://github.com/taitran501/ai-harness/pull/143)
- **Branch**: `perf/test-suite-slow-setup`
- **Status**: open
- **Commits**: `7ca0d50`

## Why

A per-module timing audit of the test suite (the ~16 min full suite was flagged
as debt) showed the slowness concentrates in a few very slow tests. Using
`tools/timing/_measure_modules.py` and `pytest --durations=20`, the largest
*avoidable* cost was isolated to `_make_toolchain_workspace` in
`tests/integration/test_framework_adoption.py`: it copied the **entire repo**
(~28.8 MB / 1700 files, including a 16.5 MB `scratch/` tree, `build/`, `docs/`,
`tests/`) into a temp workspace for each of 3 tests — even though the child
processes only import `harness.*` and `tools.*` from that copy (PYTHONPATH
points there). Measured copy cost: **5.8 s/call whole-repo vs 0.44 s/call** for
just the two packages.

## What changed

- `tests/integration/test_framework_adoption.py`: `_make_toolchain_workspace`
  now copies only the `harness/` and `tools/` packages (ignoring `__pycache__`)
  instead of the whole repo. Behavior is unchanged — the child processes still
  import the same modules from the workspace copy.

## Approach

Data-driven: measured per-test durations first (`pytest --durations=20`), which
isolated the 3 `_make_toolchain_workspace` callers as the slowest tests in the
module (37.1 s / 14.6 s / 7.0 s). Verified the child processes only import
`harness.*` + `tools.*` (`skill_injector` generates SKILL.md from in-code strings
and reads the task config from the workspace, not the repo copy;
`agent_bridge_cli` only imports harness). Confirmed the lean copy is sufficient
by running all 3 tests and the whole module.

Considered and rejected:
- Copying the whole repo but adding more ignore patterns (scratch, build, docs,
  tests) — more fragile (must enumerate every unneeded dir) and slower than
  copying just the two needed packages.
- Optimizing the other slow modules (`test_runner`, `research_continuity`,
  `kaggle_runtime`) — they are slow because they exercise real heavy
  functionality (14 full runner-runs, genuine evidence sealing, subprocesses);
  optimizing them would reduce coverage.

## Evidence

- The 3 affected tests: **58.7 s -> 20.0 s** combined (all pass).
- Whole `test_framework_adoption` module: **94 s -> 50.4 s** (83 passed).
- Full suite: green (exit 0). ruff clean. `git diff --check` clean.

## Impact & follow-ups

- Saves ~44 s from the full suite (framework_adoption ~46% faster).
- The remaining slow modules are slow for legitimate reasons. If a large
  wall-clock reduction is wanted, parallelization (pytest-xdist, already a
  declared test dep) is the bigger lever — tracked as a separate follow-up, not
  part of this change.
