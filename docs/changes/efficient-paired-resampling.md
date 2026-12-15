# Batch paired F1 resampling with bounded memory

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `perf/efficient-paired-resampling`
- **Status** Open
- **Commits** Pending

## Why

The fixed-class macro-F1 adapter still expanded sampled groups into rows on
each draw, then counted truth and predictions twice. The process-local
evaluation cache was unbounded and could reuse results under the wrong
workspace or a stale index entry.

## What changed

Compute class counts for each group or distinct truth and prediction triple.
Use batched integer multiplicities for macro, micro and weighted F1. Keep
the original draw order and the scalar fallback for wide summaries.
Bound cached intervals to 128 entries, scoped by workspace, registration
and reservation. Verify the current index and receipt on each cache hit.

## Approach

Draw the same units in the same order, including per-stratum random calls.
Count repeated units, multiply by their precomputed class counts, and
recompute both nonlinear metrics for each draw. The summary is capped at
one million cells. Draw batches target 131,072 cells or a single large draw.
Custom evaluators and conditional or masked targets keep the generic path.

## Evidence

Seven focused tests cover exact per-draw equality across three F1 metrics,
three sampling schemes and 269 draws per combination, generic scorer parity,
forced fallback, and cache reuse and invalidation.

On one local synthetic run with 100,000 rows, five classes and NumPy seed
2026, 1,000 paired macro-F1 draws took 5.949 seconds with scalar counts and
1.481 seconds in batches. For 10,000 groups of ten, runtime fell from 9.175
to 0.732 seconds. Both interval dictionaries matched exactly. Timing includes
sampling and summary construction and excludes file I/O and label encoding.

## Impact and follow-ups

Speed depends on vocabulary and group structure. Process restarts recompute
intervals because a serialized decision alone cannot establish correctness.
