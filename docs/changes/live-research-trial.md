# Run a local research trial through independent confirmation

- **Date** 2026-12-15
- **PR** Pending
- **Branch** `feat/live-research-trial`
- **Status** Open
- **Commits** Pending

## Why

The scripted benchmark covers admission and planning. We also needed to
see what happens when a research agent reacts to actual model errors,
uses up a comparison budget and faces an uncertain holdout result.

## What changed

- Added a [step-by-step trial](../research_continuity.md#run-a-live-local-trial-with-a-research-agent)
  and the three proposals and retrospective from one interactive session.
- Reused the local runner, sealed evidence, intervention checks, research
  memory, paired evaluation and macro review across separate CLI invocations.
- Added an opt-out for global skill installation during attachment. Trial
  workspaces opt out. The test runner directs global skill writes from
  disposable attachments to a temporary directory.
- Added six tests covering isolation, smoke failure, intervention scope,
  selection, closure and split drift.

## Approach

An interactive coding agent chose each new probe after reading the previous
result. The trial treats the 64 pixel intensities as numeric tabular inputs.
Seed 42 fixes the stratified discovery and confirmation split and the three
discovery folds. All three experiments use the same logistic control.
The minimum absolute macro-F1 gain is 0.005. A gain clearing that threshold
also needs a positive one-sided lower bound from 10,000 paired row resamples
stratified by label, with a Bonferroni horizon of three during discovery.

After reviewing the three outcomes, the tool checks the original training
frame hash, seals the selection in an exclusive file and reconstructs the
selected model from verified run evidence. The confirmation workspace
has its own control and a comparison horizon of one.

## Evidence

On Windows, Python 3.11.9 and scikit-learn 1.8.0, the live trial and a
fresh-directory replay produced the same scores and decisions.

| Model | Discovery macro-F1 on 1,437 rows | Errors | Decision |
|---|---:|---:|---|
| Raw logistic control | 0.961033 | 56 | Control |
| Random forest | 0.976350 | 34 | Confirmation required |
| Standardized logistic | 0.964489 | 51 | Below minimum effect |
| Raw logistic with C = 0.001 | 0.957602 | 61 | Below minimum effect |

The forest's adjusted discovery lower bound was +0.004718.
On 360 disjoint holdout rows, it corrected nine control errors and introduced
four. Macro-F1 rose from 0.958075 to 0.972076. The one-sided 95% lower
bound of −0.002617 left the outcome `inconclusive` with
`UNCERTAINTY_NOT_CLEARED`. The harness recorded no supported improvement.

## Impact and follow-ups

This is one interactive trial on a small, public dataset. It exercises the
tabular path and the decision gates. Agent quality across tasks, unseen
datasets, competition performance and vision pipelines remain unmeasured.
A repeat of the same proposals and data checks reproducibility only.
