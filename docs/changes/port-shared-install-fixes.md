# Port competition fixes from the shared install back to main

- **Date**: 2026-12-18
- **PR**: [#167](https://github.com/taitran501/ai-harness/pull/167)
- **Branch**: `port/shared-install-fixes`
- **Status**: open
- **Commits**: 24 cherry-picks (`-x`, original SHAs in each message)

## Why

The shared framework checkout (`HARNESS_FRAMEWORK_DIR`, `C:\Users\trant\ai-harness-framework`)
diverged from origin on 2026-11-14 (after #137). During real Kaggle competitions
it collected 29 local commits that never reached GitHub, while origin moved 58
commits ahead. A plain `ai-harness sync` or `git pull` conflicts in 11 files and
risks losing those fixes. Until they are on main, the shared install cannot be
brought up to date and workspaces miss #138–#165.

## What changed

Ported (cherry-picked onto origin/main, oldest first):

- `ea64d8d` feat(kaggle): support runtime.kaggle_datasets in kernel metadata
- `061dbe3` fix(kaggle): handle Kaggle auto-extracted code bundle in runner
- `9e5d8d4` fix(kaggle): dynamic mount discovery for model resources and exact error contracts
- `da64763` feat(kaggle): dataset metadata matching fallback in find_dataset_mount
- `ce304c2` fix(kaggle): skip pycache bytecode files during dataset restoration
- `e88e222` feat(kaggle): bundle workspace python files and bootstrap task package in runner
- `a1ee950` fix(kaggle): include assets directory with manifests in code bundle
- `298dbf4` fix(kaggle): include splits and ignore raw model/data files in code bundle
- `8189a8c` perf(kaggle): skip local dataset hashing when external Kaggle dataset slug is declared
- `3c3ebe1` fix(kaggle): package assets manifests and splits definitions into code bundle
- `6928b69` fix(kaggle): exclude splits from code bundle and tolerate identical files in restore_dataset
- `9d5fd3e` fix(runner): show both stdout and stderr on custom script failure
- `54a449b` feat(runner): stream custom script adapter output when stream_output is enabled
- `8feb287` fix(task_spec): avoid dropping datasets with eval in name when loading train split
- `b29e19f` fix(kaggle): increase max consecutive errors tolerance during dataset propagation
- `be1f3c0` fix(kaggle): detect push errors in cloud runner stdout
- `2de8a4b` fix(evaluation): include condition fallback value in prediction batch validation
- `92815dc` fix(evaluation): allow condition fallback values in class validation
- `785674f` fix(runner): support unhashable types in fold prediction ensembling
- `5ba573b` fix(kaggle): use --page-size instead of -v in preflight auth probe
- `acbe4dc` fix(runner): handle inhomogeneous prediction shapes in finalization
- `a599a5a` Respect conditional class fallbacks during prediction audit
- `7897a2a` Avoid re-evaluating paired decisions in research ledger queries
- `182f755` Prepare exact Macro-F1 scoring for paired bootstrap

Not ported, already on main in equivalent form:

- `1282dda` workspace-local TaskPlugin discovery (identical code on main).
- `f543b10`, `c95bf32`, `de574d0` Colab backend, workspace scorer, research staging (landed via #138).
- `453d582` `--dry-run` CLI flag (main already parses and forwards it).

## Approach

- `git cherry-pick -x` of each commit not already on main. Patch-id matching found none upstream, so equivalence was checked by content (share of added lines present on main) and by symbol search.
- Conflict resolution:
  - `docs/changes/README.md`: kept main's index; the ported change docs are indexed in this PR.
  - `harness/research_memory.py` (`ac8f9ed`): main's `review()` already calls `sync(evaluate_decisions=False)`; kept main's hunk, other call sites ported.
  - `harness/decision_rules.py` (`75c7e09`): main's #146 prepares F1 for **primary** metrics; the local commit adds an exact **subtask** Macro-F1 path via the new `TaskPlugin.prepare_subtask_macro_f1` hook. They are complementary, so both are kept (subtask path runs after the primary one and verifies itself against full scoring).
- A backup branch `backup/local-pre-sync-2026-12-18` in the shared install keeps all 29 original commits.

## Evidence

See PR for full-suite and ruff results.

## Impact & follow-ups

- After merge, the shared install can be reset to origin/main (backup branch kept), giving workspaces #138–#165 plus these fixes.
- `runtime.kaggle_datasets` and `stream_output` are new task-config options on main.
