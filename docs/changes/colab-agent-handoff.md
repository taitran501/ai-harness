# Verify agent-driven Colab execution and first baseline audit

- **Date** 2026-12-16
- **PR** Pending
- **Branch** `fix/colab-agent-handoff`
- **Status** Open
- **Commits** Pending

## Why

A live CPU job completed, downloaded valid artifacts and then failed
automatic validation because the first baseline had no predecessor.
The agent summary showed completion and identity verification alone.
An agent that exits after dispatch could also lose transport failure
details when its monitoring thread exits.

## What changed

The generated skill and workflow guide cover consent, smoke, CPU selection,
dispatch and job inspection. Colab records a bounded failure phase and
exception type for the next CLI process. Job summaries show audit status.

## Approach

The shared job manager passes `--allow-initial` only for validation of
a verified first baseline. Require the sealed config hash, matching
experiment ID, baseline branch, no parent, no competing run manifest
and no configured comparison. An unavailable explicit baseline still
fails the audit. No submission permissions change.

## Evidence

Google Colab CLI 0.8.0 and the agent CLI ran a built-in Iris logistic
model with three folds on CPU. The upload fingerprint covered one
training CSV. All 120 OOF predictions returned, macro-F1 was 0.958327,
identity verification passed and the session terminated. A fresh
`colab sessions` query reported no active sessions.

The original job retained its failed audit. Running the patched
post-processing step locally on the same verified artifacts produced
a passing validation receipt with `dispatch_authorized=false`.
Tests simulate provisioning, upload, execution and download errors and
reload each failed job in a fresh manager. They also cover exclusions
for the initial audit and the generated agent instructions.

## Impact and follow-ups

The live check covered one CPU session. GPU allocation, external model
downloads, custom training scripts and other providers remain untested
in this check. A new workspace attachment or skill refresh is required
to see updated instructions in an existing generated skill.
