# Compare full validation runs

In an attached workspace, start with two completed experiments. The commands
below revalidate the files and replay the scorer. They do not launch training
or change the promotion decision.

```bash
ai-harness-agent act --action compare_experiments --baseline exp001 --candidate exp002 --limit 10
ai-harness-agent act --action inspect_episode --baseline exp001 --candidate exp002 --episode-id 001
```

Use `next_offset` as `--offset` for the next page. Each response includes the
manifest digests and the comparison identity. The default partition is OOF.
Use `--partition confirmation` only for a pair of verified confirmation runs.
Both runs need matching truth, scorer, data, IDs, fold assignments, selected
variant and class order. An incomplete pair fails comparison.

Positive gain follows the task's optimization direction. A changed prediction
can still be a tie. Per-ID outcomes are available for simple single-target
accuracy or when the task scorer returns `episode_scores`, a mapping from
**string** validation ID to a finite number whose mean equals the primary
score. Otherwise `outcomes` is null. For example, macro F1 is a population
metric. Never treat a label change as an individual F1 improvement.

## Add optional stage evidence

A script or pipeline stage can write a trace once during the active run.
Use the IDs selected by `load_validation_manifest()`. Supply one ordered
sequence per validation ID. Each stage name should identify a computation
and contain no private data. Use stable JSON values from your own pipeline.

```python
from harness.episode_trace import write_episode_trace

write_episode_trace(
    (i, [("input", inputs[i]), ("output", outputs[i])])
    for i in validation_ids
)
```

The helper writes stage names and SHA-256 digests to `episode_trace.jsonl`.
Hashes can reveal low-entropy values by guessing. Treat this file as sensitive.
The runtime seals it with the predictions. Do not add traces to finished runs.
If either trace is absent the status is `unavailable`. Extra or duplicate IDs
are rejected. The first recorded difference uses a zero-based step index.
It identifies where to inspect and cannot establish causation.

## Evaluate declared groups

Run `ai-harness-agent act --action check_regressions --param-file groups.json`.
Start with [the executable example](../examples/interactive_agent/groups.json).
Provide the baseline and candidate IDs and one or more uniquely named groups.
Every group sets its own tolerance and minimum independent sample count.

- `where` maps columns of the sealed validation truth to a value or list of allowed values. All columns must match. Use an empty object for all rows. Groups may overlap.
- `max_drop` is an absolute tolerance in primary metric units. Gain is positive for improvement in either optimization direction.
- `min_units` counts independent units (at least two). Set `unit_column` at the top level for clustered sampling. The default is the task's group column when declared, otherwise rows. A group containing many rows from one speaker can still have just one unit.

The action computes a paired percentile bootstrap interval using the same
draws for both runs. It samples whole units and adjusts the two tails for
the number of groups in this request. Defaults are `confidence_level=0.95`,
`resamples=2000` (minimum 1000) and `seed=42`. The interval reflects the
observed data. Very small or identical samples can give degenerate bounds.
Repeated exploratory requests are outside the multiplicity adjustment.

The response distinguishes an observed drop from a statistical finding.
`regression` requires the whole interval below the allowed boundary.
`within_limit` requires the lower bound at or above it. Other outcomes
include `inconclusive`, `insufficient_units` and `unsupported_metric`.
Use verified mean episode scores or supported single-target accuracy, MAE,
RMSE or fixed-class macro, micro and weighted F1. F1 is recomputed on each
sample. Group reports are retrospective diagnostics. Promotion and submission
still require the registered decision and normal approvals.
