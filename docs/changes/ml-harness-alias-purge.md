# ML-harness alias package purge (Phase 1)

- **Date**: 2026-12-11
- **PR**: — (working tree)
- **Branch**: `main`
- **Status**: open
- **Commits**: — (pending)

## Why

The 2026-12-11 health check found the `ai_harness`/`ml_harness` alias packages
still shipped: two ~80-line meta-path shims that are copy-pastes of each other,
three legacy `ml-harness*` console-script entry points, and packaging includes
for both. The 2026-10-13 rebrand (`docs/changes/rebranding-fast-testing.md`)
created them purely to absorb stale imports, and the follow-up eradication pass
removed the UI keys and runtime manifests but left the packages in place. They
are dead weight: nothing in the live tree imports them except one test that
asserts they exist. The full inventory and the Phase 2 decision (legacy
`.ml-harness` workspace runtime fallback) live in
`docs/plans/ml_harness_purge_and_debt_roadmap.md`.

## What changed

- **Deleted** `ai_harness/__init__.py` and `ml_harness/__init__.py` (the
  `_AliasFinder`/`_AliasModuleLoader` meta-path shims).
- **`pyproject.toml`**: removed the `ml-harness`, `ml-harness-agent`,
  `ml-harness-run` console scripts; package include reduced to
  `["harness*", "tools*"]`.
- **`harness/status_report.py`**: `HARNESS_PACKAGE_CANDIDATES` reduced to
  `("harness",)`.
- **`tests/unit/test_evaluation_contracts.py`**: `test_import_aliases` →
  `test_public_api_imports`; keeps the harness-side alias checks
  (`harness.agent.AgentBridge`, `kaggle_manager`, `SubmissionValidator`) and
  drops the `ai_harness`/`ml_harness` import assertions.
- **Added** `docs/plans/ml_harness_purge_and_debt_roadmap.md` (inventory,
  Phase 2 options, module-debt roadmap).

Deliberately kept (see plan §2C): the `ai_harness.task_plugins` entry-point
group (public plugin contract), the legacy skill-dir purge lists in
`skill_injector.py`/`project.py` (cleanup features), the hygiene/cleaner
`.ml-harness` detection (migration aid), the `ai_harness_ui_lang` localStorage
key, and the `ai_harness` legacy clone *directory* names in `sync.py`/`toolchain.py`
(Phase 2 scope).

## Approach

Mechanical removal verified by a repo-wide reference sweep (`git grep` +
recursive scan) before deleting: the only live consumers were `status_report.py`
(probing install location) and the one alias test. Historical docs
(`WORK_LOG.md`, `docs/changes/*.md`) are records and were not rewritten. The
Phase 2 legacy-workspace fallback was split out because it is a behavioral
change (workspace detection), not dead code, and needs an explicit decision.

## Evidence

- `ruff check harness/ tools/ tests/` — all checks passed.
- `python tools/run_tests.py --smoke` — 84 tests OK (18.5s).
- `python tools/run_tests.py --fast` — 1144 tests OK, 2 skipped (499s).
- Post-change `git grep 'ai_harness\|ml_harness' -- harness/ tools/ tests/
  pyproject.toml`: only keep-list references remain (plugin group,
  `_ai_harness_commands`, clone dir names, minified dashboard bundle).

## Impact & follow-ups

- Environments with an editable install must run `pip install -e .` to refresh
  console scripts; the `ml-harness*` shims then disappear from the environment.
- **Follow-up (Phase 2, pending decision)**: remove the legacy `.ml-harness`
  workspace manifest fallback (`project.py`, `repair.py`, `status_report.py`,
  `dispatch_audit.py`, `artifacts.py`, `submission_gate.py`,
  `agent_bridge.py`, `bridge_actions.py` + tests). Options and recommendation
  in the plan doc §4.
- **Follow-up (debt roadmap)**: versioning hygiene, root `train.py` removal,
  bridge-layer split — plan doc §5.
