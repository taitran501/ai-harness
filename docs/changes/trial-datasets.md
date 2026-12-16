# Compare local research decisions across datasets

- **Date** 2026-12-16
- **PR** Pending
- **Branch** `feat/trial-datasets`
- **Status** Open
- **Commits** Pending

## Why

The Digits trial advanced a forest. Test how the same admission rules
handle weaker gains, ties and a solver warning on different data.

## What changed

Added Wine and Iris as local dataset choices, saved both proposal sequences
and reviews, and checked split and dataset continuity across restarts.
Digits remains the default.

## Approach

Choose the dataset once at start. Derive class labels and numeric columns
from discovery data. Use the attached task to reconstruct the matching
split and rule family for confirmation. Round-trip numeric values through
the CSV loader before comparing the regenerated training hash.

An interactive agent selected each intervention after viewing previous
results. Wine started with standardization after raw logistic regression
hit its iteration limit. Iris started with randomized trees because all
baseline errors involved the same two labels.

## Evidence

Each task ran a baseline and three paired comparisons with smoke checks.
Separate CLI processes read the same evidence after each restart.

| Discovery set | Control | Forest | Standardized | Third probe |
|---|---:|---:|---:|---:|
| Wine, 142 rows | 0.952200 | 0.951504 | 0.972387 | 0.965912 at 5,000 iterations |
| Iris, 120 rows | 0.958327 | 0.941585 | 0.958327 | 0.941658 at C = 100 |

All values are three-fold out-of-fold macro-F1. Wine's two positive
effects had adjusted lower bounds of −0.021448 and −0.019644.
Iris had no positive effect. Both reviews completed, all six decision
receipts revalidated, and neither trial created a confirmation workspace.

## Impact and follow-ups

These small datasets exercise stop decisions. Wine's control had a
convergence warning, so the apparent scaling effect warrants a comparison
against a converged control on fresh data. The three datasets share a
tabular classification protocol and do not establish general agent quality.
