# Find a regression in a synthetic agent replay

Install this revision of the harness as described in the repository README.
Copy this example into a new directory and run the following commands from
that copy. The replay uses fixed synthetic actions, local CPU and no accounts.
The two configs only replay the supplied fixture. They do not train a model.
Use a fresh copy to repeat the exercise because full runs are immutable.

```bash
ai-harness onboard --project-root .
ai-harness validate-task --config configs/task.yaml
ai-harness attach --local-only --project-root . --task-config configs/task.yaml
ai-harness-agent context
ai-harness-run --config configs/control.yaml --debug --fold 0
ai-harness-run --config configs/control.yaml
ai-harness-run --config configs/candidate.yaml --debug --fold 0
ai-harness-run --config configs/candidate.yaml
ai-harness-agent act --action compare_experiments --baseline control --candidate candidate
ai-harness-agent act --action inspect_episode --baseline control --candidate candidate --episode-id 1
ai-harness-agent act --action check_regressions --param-file groups.json
ai-harness-agent context
```

The test scorer checks the number of calls against each validation label.
The score rises from 0.50 to 0.75 across 12 IDs. Six improve, three regress
and three tie. For episode 1 the first recorded difference is step 1,
`output`. The `quiet` group regresses, `active` stays within its declared
limit and `other` has insufficient units. These tiny groups exercise the
code paths only. Choose practical thresholds and sample sizes for real work.

Run this last command separately. An exit code of 1 with
`REQUIRES_PAIRED_GAIN` is expected. One of two held-out outputs changed and
the diagnostic report cannot authorize a pitch.

```bash
ai-harness preflight .ai-harness/artifacts/agent/candidate/test_predictions.csv --incumbent .ai-harness/artifacts/agent/control/test_predictions.csv
```

When adapting this to a competition, review the task and data with the user,
preserve the split protocol and register research decisions before managed
validation. Replace the replay with the actual predictor, the toy scorer
with the official metric and the group rules with relevant criteria. See
[episode comparisons](../../docs/episode_comparison.md).
