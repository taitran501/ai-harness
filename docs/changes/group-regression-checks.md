# Check paired regressions on declared validation groups

- **Date**: 2026-12-16
- **PR**: [#161](https://github.com/taitran501/ai-harness/pull/161)
- **Branch**: `feat/group-regression-checks`
- **Status**: open
- **Commits**: See branch history

## Why

An average gain can conceal a consistent loss for one group. Agents also need to distinguish sparse evidence from a measured regression.

## What changed

- Expose check_regressions with explicit truth filters, tolerances, minimum independent units and bootstrap settings.
- Show pair diagnostics in compact context after two verified runs.
- Provide a runnable CPU example with scripted interactive predictions, test preflight and a group report.

## Approach

Reuse the sealed-pair resolver and paired bootstrap. Add optional two-sided bounds with per-request multiplicity correction and keep one-sided promotion checks intact. Use fresh scorer outputs for additive scores and recompute supported non-additive metrics on each draw.

## Evidence

Ran the example from a source checkout and from an isolated wheel installation. Each showed 0.50 to 0.75 overall, 6 wins, 3 losses and 3 ties. The declared quiet group regressed and the other group had too few units. Fifteen focused tests passed against the installed package, including clustered MAE and RMSE and legacy lower-bound checks.

## Impact & follow-ups

Diagnostic only. The checks use sealed truth columns and require the task scorer to supply per-ID scores for custom metrics. The example uses deterministic fixtures and makes no competition performance claims.
