# Show the locked baseline anchor as the comparable control in the HUD

- **Date**: 2026-12-17
- **PR**: [#164](https://github.com/taitran501/ai-harness/pull/164)
- **Branch**: `fix/hud-baseline-anchor`
- **Status**: open
- **Commits**: pending

## Why

In a blind-agent audit on a mock competition, an agent with no prior memory
established the baseline anchor successfully, but the next context HUD still
said "Verified incumbent: unknown (no current machine-verified incumbent)". A
validated incumbent only exists after a supported decision-rule promotion, so
between baseline and first promotion the agent was told there was nothing to
compare against, although the anchor (id, metric, score) is already in the
packet under `gates.baseline_evidence`. The same audit found the phase
"Guiding Question" and several data-readiness messages hardcoded in Vietnamese
inside an otherwise English agent HUD and API, and a blocker that read
"0 data risks need your confirmation".

## What changed

- `harness/bridge_hud.py`: when no validated incumbent exists and the baseline
  is locked with evidence, the incumbent section shows "none promoted yet" plus
  the locked baseline anchor id, metric and score as the comparable control.
- `harness/competition_state.py`: phase questions and data-readiness warning
  titles/details are English; the data-review blocker wording handles a zero
  warning count.
- `tests/unit/test_context_rendering_budget.py`: anchor shown when locked,
  hidden when unlocked, replaced by the promoted incumbent once one exists.

## Approach

The HUD only reads evidence the bridge already validated
(`validate_baseline_artifact` stores it when the anchor is locked), so no new
state is introduced and the anchor is never called an incumbent. The dashboard
already localizes its own strings through `i18n.ts`, so the backend strings are
made English, matching the rest of the agent-facing text.

## Evidence

- New HUD test passes; rendered against the audit workspace the section reads
  "Verified incumbent: none promoted yet. Comparable control: locked baseline
  anchor exp000_baseline; metric=roc_auc; score=1.0. ...".
- Full suite and ruff results are recorded in the PR.

## Impact & follow-ups

None.
