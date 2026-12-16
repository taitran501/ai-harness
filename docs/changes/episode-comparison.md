# Compare sealed runs and inspect individual validation episodes

- **Date**: 2026-12-16
- **PR**: Pending
- **Branch**: `feat/episode-comparison`
- **Status**: open
- **Commits**: See branch history

## Why

A higher aggregate score can hide regressions. Script scorers also failed to load in journal sync and preflight when the process started outside the competition workspace.

## What changed

- Add compare_experiments and inspect_episode with exact identity checks, pagination and optional stage digests.
- Bind journal and preflight validation to the caller workspace. Keep script-supplied structured test outputs intact.

## Approach

Recompute both selected scores with the existing evidence resolver. Use verified per-ID scorer values that aggregate to the primary score or single-target accuracy. Keep raw trace payloads out of artifacts and agent reports.

## Evidence

12 comparison and Bridge boundary tests passed. The script fixture runs a one-fold smoke probe and two complete runs, checks 8 improvements and 4 ties, then verifies candidate preflight. A second pair shows equal accuracy with 10 wins and 10 losses.

## Impact & follow-ups

Trace collection is opt-in. Existing runs remain readable without trace data. No per-ID wins are inferred from aggregate-only metrics.
