# Legacy .ml-harness workspace fallback removal (Phase 2, Option B)

- **Date**: 2026-12-11
- **PR**: — (working tree)
- **Branch**: `main`
- **Status**: open
- **Commits**: — (pending; follows the Phase 1 alias purge)

## Why

The 2026-10-13 rebrand kept a dual-path back-compat layer so old
`.ml-harness` workspaces would keep working, with the explicit intent to
"fully remove [it] in the follow-up `mlh-` eradication"
(`docs/changes/rebranding-fast-testing.md`). That eradication removed the UI
keys and runtime manifests but left the workspace-manifest fallback alive in
eight modules. Phase 1 (preceding commit) removed the alias packages; this
change completes the purge by removing the runtime fallback, per the decision
recorded in `docs/plans/ml_harness_purge_and_debt_roadmap.md` §4 (Option B:
remove fallback, keep migration aids).

## What changed

- **`harness/project.py`**: removed `LEGACY_MANIFEST_RELATIVE_PATH` and its
  three fallback sites (`resolve_project_root`, `HarnessProject.__post_init__`,
  `HarnessProject.discover`). Workspace detection now honors only
  `.ai-harness/project.yaml`.
- **`harness/repair.py`**: `_find_artifacts_dir` no longer falls back to the
  legacy manifest; the "no attached project" error message no longer mentions
  `.ml-harness`.
- **`harness/status_report.py`**: project/session/artifact-health sections
  check only the canonical manifest.
- **`harness/dispatch_audit.py`**: removed `_LEGACY_MANIFEST_NAME` and the CWD
  legacy check; docstring updated.
- **`harness/artifacts.py`**: `validate_test_prediction` parent-scan checks
  only `.ai-harness/project.yaml`.
- **`harness/submission_gate.py`**: workspace-required check is canonical-only.
- **`harness/agent_bridge.py`, `harness/bridge_actions.py`**: experiment-ID
  allocation/collision scans no longer walk `.ml-harness/artifacts`.
- **`harness/cleaner.py`** (migration aid, kept): a legacy directory carrying
  its own `project.yaml` is now explicitly added to the protected list. This
  protection previously came implicitly from the discovery fallback; it is
  preserved so the cleaner never deletes a directory that still looks like a
  workspace.
- **`tests/evidence_fixtures.py`**: `make_project` writes
  `.ai-harness/project.yaml` instead of `.ml-harness/project.yaml`.

Deliberately kept (migration aids): `hygiene.py` `legacy_harness_dir` finding,
`cleaner.py` legacy scan + `--legacy` CLI flag, and the attach-time legacy
skill-dir purge in `skill_injector.py`/`project.py`.

## Approach

Option B from the plan doc: remove the runtime fallback everywhere workspace
*identity* is resolved, but keep the tools that help users find and archive
leftover `.ml-harness` directories. The cleaner's protection semantics are
preserved via an explicit legacy-manifest protection rule instead of relying on
the discovery fallback. Historical docs are not rewritten. Old workspaces
recover via `ai-harness attach` (or reviewing and renaming the directory).

## Evidence

- `ruff check harness/ tools/ tests/` — all checks passed.
- `python tools/run_tests.py --smoke` — 84 tests OK.
- Targeted suites for the touched areas: `test_repair_integration.py` 88 passed,
  `test_state_integrity.py` + `test_task_spec.py` 62 passed,
  `test_audit_hardening.py` + `test_prediction_boundaries.py` 19 passed,
  `test_submission_manager.py` 102 passed.
- `python tools/run_tests.py` (full suite) — 1324 tests OK, 2 skipped (700s).
- `git grep 'LEGACY_MANIFEST'` — no residual references.
- Diff confined to 12 files (+58/−45) including docs.

## Impact & follow-ups

- Workspaces whose only manifest is `.ml-harness/project.yaml` are no longer
  recognized as attached; `ai-harness status`/`repair`/`SubmissionGate` will
  report "not attached" until `ai-harness attach` is run. This is the intended
  end-of-life for pre-rebrand workspaces.
- The migration aids (`ai-harness clean --legacy`, hygiene advisory) remain
  until a later release confirms no workspace depends on them, then can be
  removed for a fully prefix-free tree.
- Remaining debt roadmap (versioning, `train.py`, bridge split, …) is tracked
  in the plan doc §5.
