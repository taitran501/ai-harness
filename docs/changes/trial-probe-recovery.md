# Resume a trial after a smoke failure

- **Date** 2026-12-16
- **PR** Pending
- **Branch** `fix/trial-probe-recovery`
- **Status** Open
- **Commits** Pending

## Why

The trial allocated experiment IDs from completed runs but created a config
before the probe. A failed probe left the next ID occupied and prevented a
new session from testing a correction.

## What changed

The trial records failed smoke executions with their experiment, insight,
config name and exception type. Discovery can retry its baseline or take
a revised proposal after diagnosis. The original config stays available.

## Approach

Count failed smoke events for the current ID and use a fresh config suffix.
Exclusive creation protects prior attempts. Run the smoke gate on every
attempt. Full-run failures never advance the suffix. Selection remains closed
after a holdout choice.

## Evidence

In separate local CLI invocations on Digits, an invalid logistic C of −1
failed with zero reserved comparisons and zero decisions. C of 0.001 then
ran as exp001 using a new config and was rejected at 0.957602 macro-F1.
The agent switched to a forest for exp002. Its 0.976350 score required
confirmation. No holdout was opened. Tests cover repeated failures, a fresh
load, control retry, full-run failure and closed selection.

## Impact and follow-ups

The agent still diagnoses errors and supplies the next proposal. Recovery
requires a recorded smoke failure. Interrupted processes, pre-existing
untracked configs and failed full runs remain outside this retry path.
