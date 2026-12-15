# Verify configuration changes against the registered control

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `feat/intervention-verification`
- **Status** Open
- **Commits** Pending

## Why

Changing both features and loss was classified as a parameter edit on a
single axis. A description naming only loss could accompany both changes.
This creates a confounder even when a paired gain is real.

## What changed

Structured probes accept exact setting paths, a confounder review and an
ablation plan. Multiple paths require at least one of the two explanations.
The agent bridge reports missing and unexpected paths and checks the plan
before resource reservation. The runtime verifies the control before
reserving a local or remote comparison.

## Approach

Reuse fingerprint normalization, including the execution approach when
nondefault. Expand new or removed mappings into leaves and compare the
complete set before shortening the display. Index the contract digest in
the comparison family. Bind the execution settings and contract to the slot
and recheck them on remote startup and when evaluating imported evidence.
Registrations predating this contract keep their existing slots.

## Evidence

Eight integration tests cover hidden feature changes, missing links, failed
reservations, coordinated changes, truncated displays, dotted keys,
registration edits, legacy rules, remote drift and a successful registered
decision. Tests use synthetic sealed evidence and a local dispatch capsule.

## Impact and follow-ups

New rules without paths allow up to one changed setting. Only explicit
declarations can verify which setting was intended. A list is one setting.
This check cannot validate the scientific rationale, prove that an ablation
ran, or detect arbitrary changes inside model code.
