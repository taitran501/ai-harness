# Review repeated research before full validation

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `feat/research-novelty-review`
- **Status** Open
- **Commits** Pending

## Why

A new experiment name, a new insight and a third nearby parameter value
could consume another full validation without explaining the comparison.
The previous model-family hints also missed a mechanism reused across models.

## What changed

`review_hypothesis` returns bounded verified matches in `novelty`.
The bridge checks repeats before resource reservation and returns novelty
and configuration differences with full-validation results. A researcher
can explain intentional reuse in `research.revisit_reason`.

## Approach

Compare normalized settings with revalidated full runs. Identify seed-only
replication and two prior distinct values of the same numeric parameter with
everything else fixed. Link explicit mechanism IDs through sealed insight IDs.
Matching text or model families alone stays advisory. The bridge split test
checks the historical move at commit 47d8302 and verifies live signatures,
domains and dispatch independently so handlers can evolve.

## Evidence

Integration tests cover restart, changed inputs, unrun proposals, repeated
values, invalidated evidence, a renamed mechanism across models and a blocked
bridge action before resource reservation. The bridge test verifies that the
optional ID survives action dispatch.

## Impact and follow-ups

This is an agent bridge check. It leaves direct runner usage and smoke tests
unchanged. Unmatched work may still reproduce an earlier idea. Stable IDs
are researcher declarations. Numeric sweeps cover direct scalar fields of
`model.params` and cannot detect arbitrary changes in source code.
