# ML-Harness Prefix Purge & Module Debt Roadmap

- **Date**: 2026-12-11
- **Status**: Phases 1–2 implemented (Phase 2 = Option B: fallback removed, migration aids kept)
- **Branch**: `main` (working tree)

## 1. Purpose

Two goals from the 2026-12-11 health check:

1. **Purge** every remaining `ml_harness` / `ml-harness` trace from the live
   codebase: alias packages, CLI entry points, and (Phase 2) the legacy
   `.ml-harness` workspace runtime fallback that survived the 2026-10-13
   rebrand. The rebrand doc (`docs/changes/rebranding-fast-testing.md`)
   explicitly intended the dual-path back-compat to be "later fully removed";
   this completes that intent.
2. **Roadmap** the module debt: god modules, oversized test files, and
   versioning gaps, as bounded per-change steps.

## 2. Inventory (verified via `git grep` + recursive scan, 2026-12-11)

### A. Alias packages — REMOVE (Phase 1)

| Location | What | Action |
|---|---|---|
| `ai_harness/__init__.py` | ~80-line meta-path alias shim (copy-paste of `ml_harness`) | delete package |
| `ml_harness/__init__.py` | same shim | delete package |
| `pyproject.toml` `[project.scripts]` | `ml-harness`, `ml-harness-agent`, `ml-harness-run` entry points | remove |
| `pyproject.toml` `[tool.setuptools.packages.find]` | `ai_harness*`, `ml_harness*` in include | remove |
| `harness/status_report.py:23` | `HARNESS_PACKAGE_CANDIDATES` lists both aliases | reduce to `("harness",)` |
| `tests/unit/test_evaluation_contracts.py` | `test_import_aliases` asserts alias imports | rewrite to public-API-only test |

### B. Legacy `.ml-harness` workspace runtime fallback — REMOVE (Phase 2, pending decision)

Runtime detection treats `.ml-harness/project.yaml` as an attachment manifest:

| Location | Site |
|---|---|
| `harness/project.py` | `LEGACY_MANIFEST_RELATIVE_PATH`; fallbacks in `resolve_project_root` (L70), `HarnessProject.__post_init__` (L100-101), `discover` (L155-156) |
| `harness/repair.py` | `_find_artifacts_dir` legacy fallback (L99-106); error message (L748) |
| `harness/status_report.py` | attached-checks (L129/135, L205/211, L248/255) |
| `harness/dispatch_audit.py` | `_LEGACY_MANIFEST_NAME` (L39, L116) |
| `harness/artifacts.py` | legacy manifest check (L596) |
| `harness/submission_gate.py` | legacy manifest check (L83) |
| `harness/agent_bridge.py` | artifact scan includes `.ml-harness` (L1345-1346) |
| `harness/bridge_actions.py` | artifact scan includes `.ml-harness` (L982) |
| `tests/evidence_fixtures.py` | legacy manifest fixture (L143) |
| `tests/integration/test_repair_integration.py` | legacy repair tests (L62, 100, 140, 156, 175, 315) |

Behavioral impact: workspaces whose only manifest is `.ml-harness/project.yaml`
stop being recognized as attached. Recovery = `ai-harness attach` (or rename the
directory). No automatic migration exists.

### C. Keep — intentional, NOT debt

| Location | Why keep |
|---|---|
| `harness/skill_injector.py:730` | purges legacy `ml-harness` skill dirs from agent hosts — a cleanup feature |
| `harness/project.py:444` | attach-time purge of legacy `.agents/skills/ml-harness*` — same |
| `harness/hygiene.py:167` | flags leftover `.ml-harness` dirs so users can run `ai-harness clean --legacy` — migration aid |
| `harness/cleaner.py` + `harness/cli.py --legacy` | archives/removes legacy dirs — migration aid |
| `harness/plugins.py:14` `ai_harness.task_plugins` | public entry-point group for external task plugins — changing it breaks plugin distributions (separate decision; dual-read migration if ever renamed) |
| `dashboard/src/constants/i18n.ts` `ai_harness_ui_lang` | localStorage key; renaming resets every user's language preference |
| `harness/sync.py:30`, `harness/toolchain.py:40` | `ai_harness` as legacy clone *directory* name for single-install resolution — workspace-level, Phase 2 scope |
| `harness/api_reference.py:160` `_ai_harness_commands()` | internal name referring to the `ai-harness` CLI (project name, not alias) |
| `.gitignore:53` `/ai_harness.egg-info/` | harmless; stale egg-info still exists locally |
| `docs/WORK_LOG.md`, `docs/changes/*.md` | archived historical records — never rewritten |

### D. Out of repo scope (gitignored local artifacts)

`scratch/systemic-baseline/`, `scratch/systemic-wheel-unpacked/`,
`ai_harness.egg-info/`, `.agents/teamwork/*` (references to the old
`c:\Users\trant\Documents\ml-harness` checkout) — local only, not tracked.

## 3. Phase 1 — alias purge (implemented 2026-12-11)

Steps (all mechanical, no behavior change):

1. Delete `ai_harness/`, `ml_harness/` packages.
2. `pyproject.toml`: drop 3 `ml-harness*` scripts; drop `ai_harness*`,
   `ml_harness*` from package include.
3. `status_report.py`: `HARNESS_PACKAGE_CANDIDATES = ("harness",)`.
4. `test_evaluation_contracts.py`: `test_import_aliases` →
   `test_public_api_imports` (keeps harness-side alias checks:
   `harness.agent`, `kaggle_manager`, `SubmissionValidator`).
5. Gates: `ruff check`, `python tools/run_tests.py --smoke`, `--fast`.
6. Post-merge: `pip install -e .` to refresh console scripts (old
   `ml-harness*` shims disappear from the environment).

Change doc: `docs/changes/ml-harness-alias-purge.md`.

## 4. Phase 2 — legacy workspace fallback (implemented 2026-12-11, Option B)

Decision: **Option B — remove runtime fallback, keep migration aids.**

Removed (workspace detection no longer honors `.ml-harness/project.yaml`):

- `harness/project.py`: `LEGACY_MANIFEST_RELATIVE_PATH` constant + fallbacks in
  `resolve_project_root`, `HarnessProject.__post_init__`, `discover`.
- `harness/repair.py`: `_find_artifacts_dir` legacy fallback + error message.
- `harness/status_report.py`: attached-checks in project/session/artifact-health
  sections.
- `harness/dispatch_audit.py`: `_LEGACY_MANIFEST_NAME` + CWD check + docstring.
- `harness/artifacts.py`: parent-scan legacy manifest check.
- `harness/submission_gate.py`: workspace-required check.
- `harness/agent_bridge.py`, `harness/bridge_actions.py`: experiment-ID scans
  no longer walk `.ml-harness/artifacts`.
- `tests/evidence_fixtures.py`: `make_project` now writes `.ai-harness/project.yaml`.

Kept (migration aids, per Option B):

- `harness/hygiene.py`: still flags leftover `.ml-harness` dirs
  (`legacy_harness_dir` finding → `ai-harness clean --legacy`).
- `harness/cleaner.py` + `harness/cli.py --legacy`: still scans/archives/removes
  legacy dirs. **New safety rule**: a legacy directory carrying its own
  `project.yaml` is added to the protected list, so the cleaner never deletes a
  directory that still looks like a workspace (previously this protection came
  implicitly from the discovery fallback).
- `harness/skill_injector.py` / `harness/project.py` attach-time legacy skill
  purge (host hygiene).

`docs/plans/clean_feature_plan.md` needed no update: it describes the cleaner's
scope, which is unchanged. Old workspaces recover via `ai-harness attach` (or
renaming `.ml-harness` → `.ai-harness` after review).

## 5. Module debt roadmap (bounded, one change doc each)

Priority order (value ÷ risk):

1. **Versioning hygiene** (small): add `__version__` to `harness/__init__.py`,
   make pyproject read it dynamically, tag `v0.2.0` on next release. Closes the
   "0 tags / no version source" gap.
2. **Root `train.py`** (small): verify zero references, then remove (it only
   wraps `harness.runner.main`, already shipped as `ai-harness-run`).
3. **Bridge layer split** (implemented in `refactor/split-bridge-layer`):
   the 32 handlers in `bridge_actions.py` now live in nine domain mixins under
   `harness/bridge/actions/`; HUD rendering and parameter normalization have
   their own modules. Existing imports and `AgentBridge` behavior are preserved.
   Session/context/execution orchestration remains in `agent_bridge.py` for a
   later bounded split if needed.
4. **`dashboard_server.py`** (1698): split route groups (telemetry,
   competition-state, cloud, llm, environment) behind a small router.
5. **`competition_state.py`** (1635) / **`runner.py`** (1431): separate state
   machine from persistence; orchestration from fold execution.
6. **Oversized tests**: `test_submission_manager.py` (1677),
   `test_kaggle_cli.py` (1582), `test_framework_adoption.py` (1484) — split by
   concern inside the existing 3-tier layout.
7. **Docs naming**: new change docs use kebab-case slugs without date prefixes
   (the index carries dates).

Each step: one `docs/changes/` entry, smoke+fast gates during iteration, full
suite before push.

## 6. Verification gates

- Phase 1: `ruff check harness/ tools/ tests/` + `--smoke` + `--fast` green.
- Phase 2 (if approved): additionally the full suite
  (`python tools/run_tests.py`) because workspace-detection behavior changes.
- Rollback: `git revert` of the purge commit; alias packages are pure additions
  to restore.
