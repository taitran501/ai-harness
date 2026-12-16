# Attach interactive tasks and compare structured predictions

- **Date**: 2026-12-16
- **PR**: Pending
- **Branch**: `fix/interactive-attachment-preflight`
- **Status**: open
- **Commits**: See branch history

## Why

Mapping-shaped subtasks validated but crashed skill generation after publishing a manifest. Interactive tool-call arrays reached numeric preflight.

## What changed

- Render mapped and list subtasks and publish the manifest after required local setup.
- Decode structured OOF cells and issue JSON disagreement receipts with the existing citation and gain checks.

## Approach

Pass the prospective artifact directory directly. Align string IDs exactly, reject ambiguous JSON and compare object keys canonically while preserving list order. Changed JSON requires paired evidence before a pitch.

## Evidence

The interactive preflight and evaluation contract modules passed 32 tests, covering first attach, forced and repeated failures, local staging, ID mismatches, order and pitch validation.

## Impact & follow-ups

Interactive preflight covers one declared output. Only the task scorer can establish what the payload means.
