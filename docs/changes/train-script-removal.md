# Remove root train.py wrapper

- **Date**: 2026-12-12
- **PR**: [#140](https://github.com/taitran501/ai-harness/pull/140)
- **Branch**: `chore/remove-root-train-script`
- **Status**: open
- **Commits**: `4dc4ae6`

## Why

The root `train.py` was a thin wrapper that merged a base+experiment config and
called `harness.runner.main` — exactly what the `ai-harness-run` console script
already provides. It was a confusing duplicate entry point in a framework repo
(debt roadmap item 2, `docs/plans/ml_harness_purge_and_debt_roadmap.md` §5).

## What changed

- Deleted the root `train.py`.
- Removed the stale `train.py` reference from `docs/CORRECTNESS_CONTRACT.md`
  (the canonical-runner section no longer mentions the deleted wrapper).
- Added this change doc + index row.

## Approach

Verified removal safety with a repo-wide `git grep` for `train.py`. The only
hits are: (a) a docstring example in `kernel_dispatch.py`, (b) the "do NOT write
loose scripts (e.g. `train.py`)" guardrail text in `project.py`, (c)
skill-injector examples using `scratch/my_train.py`, (d) test fixtures using
`train.py`/`stage_train.py`/`dummy_train.py` as arbitrary sample names, and
(e) a benign-command string in `test_framework_adoption.py` that is never
executed. None import or execute the root file. The single stale documentation
reference (`docs/CORRECTNESS_CONTRACT.md`) was removed in this PR. The
`ai-harness-run` entry point (`harness.runner:main`) fully covers its
functionality, so nothing is lost.

## Evidence

- `git grep 'train\.py'` — no live code imports or invokes the root `train.py`.
- The file was never part of the `harness`/`tools` packages, so packaging and
  imports are unaffected.

## Impact & follow-ups

- Users who ran `python train.py` should use `ai-harness-run --config ...` instead.
- None for the framework itself.
