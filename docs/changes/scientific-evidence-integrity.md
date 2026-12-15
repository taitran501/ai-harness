# Verify scoring, holdouts and the evidence behind promotion

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `fix/scientific-evidence-integrity`
- **Status** Open
- **Commits** Pending

## Why

An ordinary two-fold run labeled as confirmation received independent support.
An unrelated 100-row CSV pair could cite a decision made on 40 rows. A
multiclass batch missing one declared class could return zero Brier error even
when every prediction was wrong. These cases let a valid receipt support an
incorrect conclusion.

## What changed

- The runner checks explicit data paths, detects conflicting fold assignments
  and requires complete groups on both sides of the split.
- The scorer preserves absent classes in Brier and average precision and
  propagates probability metric errors. Text tasks avoid stratifying on
  transcripts, reject missing outputs and compute only the requested metric.
- Decision rules check sealed holdout IDs and reject degenerate bootstrap
  protocols. Registration checks the insight and plan before spending a slot.
- Research memory and candidate pitch validation recheck the registered pair,
  policy, comparison slot and live evidence. The preflight checks both files.
  Text preflight reports exact disagreement in the v3 similarity field.
- Initial dispatch checks the locked baseline twice. Test evidence must carry
  its explicit split tag.

## Approach

Keep each decision linked to the original full runs. Reuse the same slot
matcher for local and remotely imported results. Rebuild formatted submissions
in a temporary directory when a preflight cites plugin output. Keep an
unsupported gain claim as a hypothesis, with the reason for the downgrade.

## Evidence

- A real local runner used 40 synthetic training rows. Registration rejected
  the K-fold control with `CONFIRMATION_HOLDOUT_REQUIRED`. A separate 40-row
  holdout with no overlapping IDs supported the change from 0.75 to 1.00
  accuracy under the same confirmation policy.
- For a three-class score with one absent class, four wrong predictions give
  Brier 2.0 and four correct predictions give 0.0.
- Tests cover stale incumbents, unrelated CSV files, cross-run gain claims,
  missing reservations, incomplete split data, bootstrap units and initial
  dispatch. Submission tests use local fixtures and fake transports.
- The full suite ran 1,350 tests with two skips and no failures. After the
  final slot, scorer compatibility and test-split checks, all 320 tests in the
  ten affected modules passed. Ruff and `git diff --check` passed.

## Impact and follow-ups

Historical evidence stays immutable. Rerun affected generic scoring tasks
under new experiment IDs when a legacy scorer hash is rejected. The current
scorer retains compatibility for unaffected tasks. Clients reading text
preflights should use `similarity.disagreement`. Numerical preflights retain
their correlation fields.

Disjoint IDs establish a structural holdout. They cannot show whether earlier
model choices used those labels outside the harness. A verified gain does
not establish which change caused it.
