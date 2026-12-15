# Review declared changes against a verified reference

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `feat/research-change-review`
- **Status** Open
- **Commits** Pending

## Why

Exact repeats already needed a reason. A parameter tweak and a simultaneous
change in data and model could both appear as related experiments, leaving
the researcher to reconstruct what varied.

## What changed

`review_hypothesis` now returns `change_review` with a reference ID, selection
source, changed key paths, total count and affected axes. It distinguishes
repeats, seed changes, changes confined to model parameters, and changes
spanning one or several axes. Output omits configuration values.

## Approach

Reuse fingerprint normalization so historical defaults, integral numeric
aliases, resolved seeds and narrative metadata follow the existing rules.
Match the registered control by ID and evidence digest, or use the requested
parent. If no reference is specified, prefer an exact repeat and then the
latest verified family member. Missing explicit evidence yields an unavailable
review. Only select paths from revalidated runs.

## Evidence

Five integration tests in `test_research_continuity` cover exact and parameter
matches, resolved seeds, bounded output, invalidated parents, and control
precedence with a stale manifest digest.

## Impact and follow-ups

The result is advisory. The scientist still determines whether several
settings implement one mechanism, and whether a change requires ablations.
Configuration comparisons cannot identify changes confined to model code.
