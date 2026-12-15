# Reuse fixed class encodings for paired macro-F1

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `perf/paired-bootstrap`
- **Status** Open
- **Commits** Pending

## Why

The generic paired bootstrap rebuilt two prediction frames per draw and
computed additional metrics for every macro-F1 comparison. At 10,000 draws,
this repeated class normalization and diagnostics 20,000 times.

## What changed

For a single generic binary or multiclass target with fixed classes, prepare
the integer labels once. For each draw count true labels, predictions and
correct predictions by class. Average the class F1 values including zero
for any class absent from both truth and predictions in the sample.

## Approach

Verify the prepared score against both recomputed full-run scores before use.
Keep the generic scorer for custom evaluators, partial masks, conditional
targets, ambiguous predictions and unsupported label sets. The existing
bootstrap still selects row, stratified or group indices and computes the
same one-sided interval. The generic scorer and its identity stay unchanged.

## Evidence

Four tests in `test_macro_f1_bootstrap` exercise the generic scorer, direct
counts under all three sampling schemes with 1,000 draws each, fallback
conditions, and a registered decision using sealed numeric predictions.

In one local timing run, 100 paired draws of 1,000 synthetic rows and five
classes (NumPy seed 2026) matched all 200 generic scores exactly. Scoring
took 7.556 seconds through the generic adapter and 0.015 seconds with the
prepared adapter including setup. Both used the same pre-generated indices.

## Impact and follow-ups

The timing covers scoring only. End-to-end time also includes validation,
file access, sampling and persistence. Custom metrics retain their original cost.
