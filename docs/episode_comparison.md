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
