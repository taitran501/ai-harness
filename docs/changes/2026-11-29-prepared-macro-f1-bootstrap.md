# Prepare Macro-F1 inputs once for paired bootstrap

- **Date** 2026-11-29
- **Branch** `fix/colab-workspace-scorer`
- **Status** Local worktree change

## Why

The StereoQueerEval decision replay rebuilt predictions and rescored every head for each of 10,000 paired draws. Several dispatch clients repeated this work before requesting cloud resources.

## What changed

Task plugins can optionally prepare a scorer for a single contracted Macro-F1 subtask. The harness checks exact agreement with full evaluation on complete evidence and on a sample with repeated rows before using it. Other metrics, custom hooks, and plugins that return no scorer use the existing paths.

## Approach

The StereoQueerEval plugin computes per-row true-positive and denominator counts from the validated labels and gold evaluation masks. The harness keeps the same paired draws, confidence settings, comparison family, and sealed artifact checks.

## Evidence

On both sealed StereoQueerEval runs with 7,627 rows each, the prepared scorer matched full evaluation exactly for each of the four heads on 26 inputs per run. The focused research and read-only context suites passed all 46 tests.

## Impact and follow-ups

Future plugin implementations must preserve evaluation behavior for absent classes and resamples with insufficient support.
