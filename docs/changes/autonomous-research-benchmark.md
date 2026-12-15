# Replay research planning across repeated sessions

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `test/autonomous-research-benchmark`
- **Status** Open
- **Commits** Pending

## Why

Individual tests of review and registration do not measure whether their
combined behavior persists as an agent accumulates decisions, revisits
rejected work and moves between research directions.

## What changed

Added a deterministic CLI benchmark and integration tests for correct
admission, unintended admission, false blocks and four restart checks.
The CLI returns JSON and a failing exit code for behavioral regressions.

## Approach

Use an isolated fixture with sealed predictions. Register and evaluate two
unsuccessful penalty variants and a successful representation change. Record
a failed smoke attempt separately. Reopen the bridge for each cycle and
inspect the next suggestion and the research review used for full validation.
Cycle through target, domain signals, architecture, ensemble and post-processing.
Mark the proposed direction deferred after each cycle because it has no result.

## Evidence

`python tools/benchmark_research_agent.py --details` matched all 30 expected
decisions for six scripted mechanisms. There were zero unintended admissions
and zero false blocks. All four recovery checks passed in each of five cycles.
Tests also inject incorrect decisions in both directions to verify detection.

## Impact and follow-ups

The benchmark exercises a scripted policy and reopened bridge instances in
one process. It does not estimate LLM discovery quality, actual compute saved
or the effect of an intervention on a competition score.
