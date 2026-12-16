# Start from a read-only competition inventory and review task setup

- **Date**: 2026-12-16
- **PR**: Pending
- **Branch**: `feat/workspace-onboarding`
- **Status**: open
- **Commits**: See PR history

## Why

An agent starting with data alone could attach a placeholder in the framework checkout or generate an incorrect objective from the final CSV column. Repeating bootstrap replaced local configurations and folds. A user with an existing pipeline could not see external scores without first adopting the full run contract.

## What changed

- Add read-only inventory, observation with optional polling, script integration hints and task preview to `ai-harness onboard`.
- Stage local-only attachments and new bootstrap projects away from the working tree. Preserve user files, skip global skills and hooks, and publish the manifest last.
- Cross-check single-target tables and explicitly declared scoring. Recognize pandas string dtypes. Count rows in delimited files and flag missing counts.
- Route new agents from the CLI and README to the same review, approval, smoke and full-validation flow. Keep an agent's original task approvals intact when initializing another directory.

## Approach

The default path reads workspace metadata. A separate command applies a reviewed draft. Unknown or conflicting objectives require review. The adapter fragment lets an agent inspect interface compatibility without executing user code. External scalar results keep provenance and never enter the managed evidence store.

## Evidence

18 focused tests passed across bootstrap, approval, bridge boundaries and CLI handoff. A fresh Python 3.11 package install with pandas 3.1.2 completed a five-fold Iris run at macro-F1 0.953329. Context and status agreed on one full run, with no self-comparison delta. A synthetic passenger fixture requested an explicit metric and preserved existing code. A text fixture selected the text path and passed the local smoke test.

## Impact & follow-ups

The safe bootstrap path expects extracted tables and a structured local description. Complex output mappings, temporal validation, multiple targets and custom scoring use an explicit contract. The observer reports bounded local metrics.json snapshots and does not attach a process or verify external results.
