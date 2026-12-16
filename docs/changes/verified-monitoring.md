# Align experiment counts, approval guidance and baseline comparisons

- **Date**: 2026-12-16
- **PR**: Pending
- **Branch**: `fix/verified-monitoring`
- **Status**: open
- **Commits**: See PR history

## Why

A fresh session reported zero experiments after a verified run while status counted eight operational directories. A missing baseline appeared as a gain against zero.

## What changed

- Use the nested competition count on start and resume. Show verified full runs separately and show the applicable review or pending approval step.
- Use a shared artifact scan for status and repair. Surface missing manifests only when run evidence is present. Use session modification time instead of UUID ordering.
- Report null differences without a baseline across validation, synthesis and external prediction registration.

## Approach

Read the existing candidate pool and preserve an actual zero score. Use the required evidence filenames to identify unsealed runs. Keep approval decisions with the operator.

## Evidence

Regression tests exercise the nested HUD, approval handoff, both metric directions, infrastructure directories and a missing manifest. Static checks passed with `ruff check harness/ tools/ tests/`.

## Impact & follow-ups

A paused action now returns exit code 2. Callers should read `observation.status` in the JSON response before proceeding.
