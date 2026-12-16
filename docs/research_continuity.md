# Research continuity

The external assistant owns scientific reasoning. The harness retains evidence,
decisions, and restart instructions so that a fresh session can continue the work.
For insight IDs, bounded probe plans, linked experiment history, lessons and resume
triage, see [the research trace protocol](research_trace.md).
`AgentBridge.start_session()` only starts an active session. It does not invent an
experiment, synthesize a portfolio, or propose freezing it.

## Durable state and evidence

`research_memory.json` lives in the resolved task artifact root, alongside the
journal, outside immutable completed experiment directories. Updates use the same
cross-process lock and atomic JSON transactions as other harness state. Records are
scoped by task and scorer identity; changing either preserves the old ledger but
does not present its decisions as current-task evidence.

The ledger records proposals, declared scientific decisions, execution observations,
and checkpoints. Completed full runs are discovered from all artifact directories
and revalidated against manifest hashes whenever queried. Probes, failed runs, and
legacy artifacts cannot become verified full evidence. A prior decision remains an
interpretation; its evidence links are checked again when displaying context.

The compact HUD shows a bounded recent summary and the latest checkpoint. Search
reads the complete ledger and full-run history, including experiments older than the
journal's display window. Restart recovery therefore does not depend on one session
or on an agent remembering to read the old Markdown graveyard.

## Iteration protocol

### Macro coverage and periodic retrospectives

The HUD and `get_macro_hypothesis_map` project nine canonical families from the
ledger: `data_and_splits`, `representation`, `architecture`, `target`,
`optimization`, `ensemble`, `post_processing`, `domain_signals`, and
`unclassified`. Record `family_id` and optional `source_refs` on each new insight;
unknown or missing families stay unclassified. Counts retain comparison groups;
the map never compares scores across split/data/scorer identities.

An open direction takes precedence in the family display (`active`), even alongside
supported mechanisms. Support requires a machine-evaluated decision whose receipt
and full-run dependencies still verify. Exhaustion applies only to registered
directions within their bounded probe budgets and stopping criteria, with terminal
evidence and documented revisit conditions. Unstructured rejection alone cannot
exhaust a family. An untried family has no registered insights or verified runs.

Every five newly verified full-run results since the last review, or a stagnation
pause not covered by that review, `RETROSPECTIVE_REQUIRED` blocks the next ordinary
full run and competition submission. Smoke/probe runs, failures, EDA and Bridge
action counts do not advance this cadence. Run-ID milestones persist across
sessions and prevent lost/tampered old evidence from discounting new results.
Inspection, notes and smoke probes remain available. The exception is a registered
stagnation recovery probe using its registered rule, pause generation and bounded
candidate budget; a freeform `recovery_probe` flag grants no exemption. Recording
a review does not clear the separate stagnation pause.

Retrieve a current `map_digest`, then submit a review through
`ai-harness-agent act --action record_macro_review --param-file retrospective.json`.
The CLI also accepts flat flags (nested values as JSON) and `--params`. The Bridge
provides session ID, task ID, review ID and current run count; explicit task/count
must match. Supported/rejected claims must cite real linked insight, decision and
candidate-run IDs. Empty evidence lists are allowed when there are no mechanisms
to cite. The untouched lead must identify an untried family while such gaps remain;
when all families have been explored, describe an untouched direction within a
family instead. Its priority and rationale are the scientist's judgment.

Example review body (replace the digest and evidence IDs with current values):

```json
{
  "map_digest": "<from get_macro_hypothesis_map>",
  "changes_since_last_review": "Representation probes are complete; target formulation remains untouched.",
  "supported_mechanisms": [],
  "rejected_mechanisms": [],
  "highest_priority_untouched": {
    "family_id": "target",
    "proposed_direction": "Test a target transformation against the fixed control",
    "rationale": "Residual slices suggest scale-dependent errors",
    "source_ref": "diagnostics:residual-slices"
  },
  "next_probe_rationale": "Changes the learning target rather than another nearby model parameter.",
  "next_action": "Register one bounded smoke probe before full validation.",
  "budget_limit": 1,
  "revisit_conditions": "Reassess after the registered stop criterion is reached."
}
```

Each mechanism claim has `family_id`, `insight_id`, `decision_id`, `run_id`, and
`mechanism_summary`. Reviews are appended to `research_memory.json` with covered
run IDs and stagnation events as the retrospective milestone, and included in
`RESEARCH_PROGRESS.md`. Stale map digests or invented support claims do not advance
the milestone. Coverage gaps are derived; high-priority leads require an explicit
sourced review, never keyword inference.

### Per-iteration actions

Use `ai-harness-agent --project-root .`:

1. Read `context` after restart/compaction and before planning an iteration.
2. Call `act --action search_research_memory` with `query` describing the mechanism,
   error slice, model, or previous decision.
3. Call `act --action review_hypothesis` with an inline `config` object or a
   workspace-relative `config_path`. Read exact matches and related approaches.
   Check `change_review` for differences in resolved execution settings. It
   compares with the registered control first, then an explicit parent. If
   neither is specified, it looks for an exact match or the latest verified
   run in the same declared model family. An unavailable explicit reference
   stays unavailable. The review lists up to 12 changed key paths and eight
   axes, with a total path count. Explain any confounders and plan ablations
   when several axes change. These hints do not establish causal effects or
   replace the exact-repeat rule.
   Inspect `novelty` for the matching verified run IDs. `unmatched` means the
   checks found no matching history. It does not establish a new mechanism.
   Supply a stable task-local `mechanism_id` such as `rare-label-weighting`
   to `record_research_insight` via `--param-file` when comparing the same
   mechanism across names or models. Different mechanisms in a broad
   `family_id` can have different IDs. Matching prose alone is advisory.
   Before bridge full validation, explain replications, reuse of an explicit
   mechanism ID, or a third distinct value of a single numeric model parameter
   in `research.revisit_reason`. Include what new evidence the comparison can
   provide. Smoke tests remain available. Exact repeats still require a reason
   at proposal time.
4. Record `record_research_insight` and save its ID. Use `plan_research_probe` to
   state the control, one intervention, alternative explanation, expected result,
   budget, and decision/stop rules. Link `research.insight_id` in the config (or
   pass `insight_id` to the bridge action). Implement through
   `create_experiment` or `write_experiment_config`, then run smoke/full validation.
   For a structured plan, copy the returned `id` and `rule_id` into
   `research.probe_plan_id` and `research.decision_rule_id`. Include the
   exact `intervention_paths` in the plan payload before running.
5. Call `record_research_decision` with `outcome` (`supported`, `rejected`,
   `inconclusive`, `deferred`), `conclusion`, optional verified experiment IDs in
   `evidence`, and `next_action`. Linked decisions also require `insight_id` and
   `lesson`; rejected/deferred directions require a `revisit_when` condition.
6. Call `record_research_checkpoint` with `summary`, `next_action`, and
   `open_questions` and active `insight_ids`. Use `trace_research_insight` to recover
   the thread; link a derived insight via `parent_insight_id`. Save enough context
   to resume without reconstructing the chat.

### Plan from previous comparisons

`suggest_next_interventions` ranks all open insights before applying the
requested limit. The default HUD still shows only three. The last macro
review's lead gets priority while its family has no verified results, followed
by other untested families. Matching uses the declared `mechanism_id` or,
when absent, only the same insight.

Read `review_queue` before spending compute. It separates missing evidence,
uninterpreted results, and execution problems from registered rejections.
When all matching decisions rejected a mechanism on the proposed control,
the mechanism moves to review. A different control or mixed evidence leaves
it available. A registered plan also fixes the metric and partition.

`review_hypothesis` returns up to three matching results in
`novelty.prior_comparisons`. Check the control, metric, partition and receipt
before interpreting the result. `declared_lesson` and `declared_revisit_when`
are prior researcher notes. Their presence does not verify a causal claim.
If the mechanism still merits testing, explain the new evidence or changed
conditions in `research.revisit_reason` and register the comparison.

### Replay research decisions offline

From the framework checkout, run `python tools/benchmark_research_agent.py`.
Add `--details` for every expected and observed decision, or `--cycles 1`
for a short check. The process exits with code 1 on a behavioral mismatch.

The default replay uses a disposable workspace with two rejected comparisons
and one supported result. Each of five cycles reopens the bridge, rotates to
an untried family and checks six proposals against the research review used
before full validation. It checks recovery of the earlier rejections, ranking,
review routing and diagnosis of an execution failure. The benchmark measures
scripted admission and planning behavior. It does not train models, call an
LLM, consume provider quota or measure leaderboard performance.

### Run a live local trial with a research agent

An agent or human can choose one intervention at a time on Digits, Iris
or Wine from scikit-learn. The CLI handles training and verification.
It never calls an LLM service. Run these commands from the framework checkout
with a new directory. The checked-in JSON files replay one recorded session.

```bash
python -m tools.live_research_trial scratch/digits start
python -m tools.live_research_trial scratch/digits propose --proposal examples/live_research_trial/round1.json
python -m tools.live_research_trial scratch/digits propose --proposal examples/live_research_trial/round2.json
python -m tools.live_research_trial scratch/digits propose --proposal examples/live_research_trial/round3.json
python -m tools.live_research_trial scratch/digits confirm --review examples/live_research_trial/review.json
```

Digits is the default. For Wine, use `scratch/wine` throughout, add
`--dataset wine` to `start` only and read the four JSON files from
`examples/live_research_trial/wine/`. For Iris, use `scratch/iris`,
`--dataset iris` and `examples/live_research_trial/iris/`. Each workspace
has its own control, comparison budget and fixed split. Choose a new
directory for a different dataset.

For a new investigation, read the JSON summary after training each model.
Use the observed confusions to write the next proposal and supply your own
retrospective. Each proposal changes exactly one setting relative to the
raw, class-balanced logistic control. Use the built-in `baseline` or
`random_forest` with explicit `params`. Each run starts with a fold-zero
smoke test. The discovery workspace seals three-fold predictions and
records the plan, evaluation and checkpoint for each comparison.

If a discovery smoke test fails, inspect the error and the saved configuration.
For a transient baseline failure run
`python -m tools.live_research_trial scratch/digits retry-baseline`.
For a failed proposal, repeat `propose` with a corrected proposal or another
mechanism. The failed attempt remains in the execution history for diagnosis.
The next config uses a suffix such as `exp001-retry1.yaml` and runs the smoke
test again. Only full validation reserves a comparison slot. This path cannot
retry a failed full run or reopen a closed selection.

`confirm` validates the three comparisons and records the retrospective.
Candidates must gain at least 0.005 macro-F1 and clear the multiplicity-adjusted
one-sided bootstrap check. The highest qualifying gain wins, with experiment
ID breaking ties. The tool closes discovery by exclusively creating
`selection.json`. If nobody qualifies, the holdout stays closed. Otherwise
it refits the control and the locked model on the discovery rows, evaluates
both on the held-out 20% in `confirmation/` and reports the paired
decision. Read `RESEARCH_PROGRESS.md` in each task's artifact directory.

The public dataset and deterministic split make this a procedural check.
The same split cannot supply fresh evidence for a follow-up study. A replay
after a failure requires a new root and counts only as a reproducibility check.

### Verify an intervention against its registered control

For a single loss change, add `"intervention_paths": ["model.params.loss"]`
to the structured `plan_research_probe` payload. For a coordinated change
use a fragment like the following with the existing decision rule.

```json
{
  "intervention_paths": ["model.params.features", "model.params.loss"],
  "ablation_plan": "Compare features alone and loss alone against the same control before attributing gains."
}
```

Use the paths from `review_hypothesis` on the intended parent. Paths name
individual settings even when a whole mapping is added. Escape literal dots
with a backslash. Lists count as one setting. An empty array declares zero
configuration changes. Without a declaration a new rule permits at most
one changed setting and reports `undeclared`. Multiple settings require
either a `confounder_review` explaining the coordinated change or an
`ablation_plan`. Explanations are researcher statements.

After linking the rule, check `change_review.intervention`. An unexpected or
missing setting blocks full validation before a comparison slot is spent.
Correct the config or register a new probe. A revisit reason cannot override
the path check. Existing registrations created before this check retain
their previous semantics.

### Example action payloads for `--params`

On PowerShell, save these objects to UTF-8 JSON files and use `--param-file` to
avoid shell quoting ambiguity; see [runtime extensions](runtime_extensions.md).

```json
{"query":"class weighting minority recall", "limit":8}
```

```json
{"config_path":"configs/exp012_loss_weighted.yaml"}
```

```json
{"outcome":"inconclusive", "conclusion":"The full score stayed below the incumbent; minority recall improved but variance needs investigation.", "evidence":["exp012_loss_weighted"], "next_action":"Inspect per-fold error slices before changing the loss again."}
```

```json
{"summary":"Weighted loss improved minority recall without a full-score gain. The previous augmentation route is deferred pending a noise audit.", "next_action":"Compare error slices for the incumbent and weighted model, then propose one discriminating probe.", "open_questions":["Are the remaining errors label noise or missing context?"]}
```

No linked full run means the decision is a declared interpretation without verified
measurement. Do not call a crashing implementation a rejected mechanism.

## Repetition and related approaches

The fingerprint compares the resolved declared execution configuration, including
the task/scorer scope. Experiment name, parent, narrative, grounding prose, reporting
location, and resolved runtime provenance do not create a new intervention.
Creation, config writes, and full validation through Agent Bridge reject the same
declared configuration under another experiment ID unless an explicit
`revisit_reason` explains why it is intentional. The reason is retained in the config
when created/written. Editing a proposal and executing its own unrun config remains
possible; completed evidence is still immutable.

This fingerprint does not establish identical data contents or identical custom
implementation. Replication, changed data, and code revisions are legitimate reasons
to revisit. Lexical narrative overlap and identical declared model settings produce
related-approach warnings, not a permanent ban. The assistant must explain the
mechanistic difference; the harness cannot prove semantic equivalence or generate
a better hypothesis on the assistant's behalf.

## Stagnation and stopping

Progress is measured against the comparable incumbent, not just the initial
baseline. Full runs are compared within task/scorer/custom-scorer/data/split identity.
The context counts consecutive non-improvements across sessions; equal scores are
not progress even when the meaningful-improvement threshold is zero. Probes and
execution failures do not contribute to this scientific plateau count.

After three comparable non-improvements, `REASSESS_RECOMMENDED` signals that the
current comparison line needs review. Inspect verified diagnostic slices, search
previous lessons, retrieve relevant discussions, and identify a distinct mechanism
with a registered control, observable result, promotion criterion, and budget/stop
rule.

For competition tasks (Kaggle, Codabench, and similar), the stagnation latch pauses
promotion and submission of that line but leaves full validation open for distinct,
preregistered mechanisms. A verified, machine-evaluated supported result can clear
the latch. Generic non-competition tasks retain the bounded recovery behavior. A
macro retrospective may temporarily gate costly runs; complete it and resume the
competition loop. Neither gate means that research is exhausted.

An active competition remains active through its official close. A high score,
plateau, new session, end of day, exhausted quota, or supported candidate does not
authorize freeze or finalization. Keep candidate slots provisional. Use
`freeze_candidate` only for explicit endgame selection at the final submission
cutoff; it is a
hard portfolio lock, not a research milestone. See
[the competition research protocol](competition_research_protocol.md).

The bridge HUD, action observations, dashboard-generated prompts, phase prompts,
repository instructions, and newly attached workspace skills expose this protocol.
Agents bypassing these interfaces can still ignore it; direct runner invocations do
not enforce the novelty gate. Completed direct runs are discoverable as verified
history when the bridge is next read. Existing user prompt packs are preserved.

## Citation continuity and evidence status

External citation state lives under `.ai-harness/evidence/` and
`.ai-harness/citation_audits/`, outside completed run directories. Audit discovery
uses root Markdown, immediate `.ai-harness/*.md`, explicitly configured files,
and the active task's resolved `ResearchMemory.progress_path`; it does not choose
a progress file by traversing other task artifacts. A missing or ambiguous active
task remains an incomplete scope.

Historical `source_refs` and topic mentions remain provenance declarations until
their exact source version and claim binding are registered and reviewed. Never
promote a legacy citation to verified because a topic file happens to exist or a
keyword appears in it. Revalidate the audit/review receipt when an insight,
candidate, submission, or remote execution depends on it. A grounded hypothesis
can proceed to a bounded probe, while external reported results and demonstrated
local gains retain separate status. Receipt hashes detect edits and stale inputs;
they do not authenticate a verifier against full-workspace rewrite.
