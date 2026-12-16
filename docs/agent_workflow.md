# AI Assistant Workflow Guide

For a single `interactive_agent` output, keep one JSON array or object in
`pred_<subtask>` per unique ID. Run `ai-harness preflight candidate.csv --incumbent base.csv`.
Object key order is ignored and list order is significant. The receipt counts
changed rows, preserving IDs such as `01` and `NA`. Identical outputs are flagged.
Changed outputs return `REQUIRES_PAIRED_GAIN` (exit 1). Cite the receipt and a
verified paired OOF gain in `validate_candidate_pitch` before pitching a candidate.

This guide describes how AI coding assistants (such as Antigravity, Claude Code, or OpenAI Codex) interact with the AI-Harness framework.

---

## 1. Core Operating Principles

1. **Context Economy**:
   Never dump raw datasets, large CSV tables, or multi-thousand-line logs into your context window. Always query task status and leaderboard standings using the Agent Bridge (`ai-harness-agent context`), which delivers a compressed Heads-Up Display (at most 4,000 characters; approximately 1,000 tokens).

2. **Atomic Interventions**:
   Modify exactly one variable between parent and child experiments (such as a feature pipeline, a loss function, or a model architecture). Shotgun iterations that change multiple components simultaneously make performance deltas impossible to attribute.

3. **Fast Probes Before Full Runs**:
   Always execute a single-fold debug probe (`--debug --fold 0`) before allocating compute to full cross-validation. This catches syntax errors, data shape mismatches, and gradient issues immediately.

4. **Task-Owned Contracts**:
   The active task plugin or declarative task specification (`configs/task.yaml`) defines data ingestion, validation splits, metrics, and submission packaging. Always adhere to declared contracts rather than inventing ad-hoc evaluation logic.

5. **Artifact Immutability**:
   Folders under `.ai-harness/artifacts/<task-id>/<exp_id>` are strictly immutable once full validation completes. Never edit files inside completed run folders.

---

## 2. The 8-Phase Competition Journey

AI-Harness organizes competition work into eight evidence-gated phases. Experiment,
candidate management, and external evaluation remain parallel while the competition
is open; final selection is an endgame action at official close, not an automatic
phase transition after a good score or plateau.

```text
1. setup        -> Configure task specifications, locate datasets, and verify dependencies.
2. understand   -> Run exploratory data analysis (EDA), inspect distributions, and verify anti-leakage invariants.
3. baseline     -> Establish a minimal working model, verify with a probe, and lock the baseline anchor.
4. experiment   -> Execute iterative AIDE UCB exploration cycles with atomic interventions.
5. select       -> Review diagnostic failure slices, error diversity, and candidate pool promotions.
6. public_lb    -> Track external competition scores (e.g., Kaggle public leaderboard).
7. final selection -> At the final submission cutoff/endgame, lock validated final candidates when the user asks to close. Keep the portfolio provisional during active research.
8. finalization -> Perform deterministic pre-submission audits and package final deliverables.
```

The workspace prompt pack and phase transitions are managed via the `ai-harness phase` CLI:
```bash
# Initialize editable phase prompts under prompts/ai-harness/
ai-harness phase init

# Check phase completion status and evidence requirements
ai-harness phase status

# Render current task context into the active phase prompt
ai-harness phase render --phase experiment

# Record the assistant's phase findings and artifact paths
ai-harness phase record --phase experiment --response-file response.md
```

---

## 3. Onboarding a competition

Work in the competition directory. Start with `ai-harness onboard`. It reads the inventory without executing a training script, attaching, updating host settings, or contacting a provider. A framework checkout points you back to the competition directory. An attached project points you to `ai-harness-agent context`. Resume with the verified section of RESEARCH_PROGRESS.md before starting another experiment.

### Observe a project

For a monitoring request, start with `ai-harness onboard --mode observe`. For ongoing observation, use `ai-harness onboard --mode observe --watch 10`. It writes one JSON line initially and another on changes, polling every ten seconds until interrupted. A producer can replace a partial JSON file on its next write. The next snapshot reflects the new file.

The observer looks for `metrics.json` under outputs, results and runs, or one directory specified by `--metrics-dir`. It checks the directory itself and the next two levels, up to 100 files. Each file contributes at most 32 scalar numeric values from its top level or its metrics object. Oversized files above 256 KiB and malformed JSON have an issue field. These observations have source paths and unverified status. They cannot establish a baseline, consume experiment budget, or support promotion. Use `ai-harness status --no-cloud` for managed run health and `ai-harness import-artifacts --scan` for existing sealed artifacts.

### Integrate existing code

Run `ai-harness onboard --mode integrate`. Treat discovered scripts and the config fragment as candidates for inspection. Check the [script interface](#custom-script-and-pipeline-scope), including `--exp-dir`, `--config`, validation IDs and the expected OOF columns. An arbitrary script may require changes before it can run under the adapter. Preserve the original data and fold assignments. A script can be reused directly when it already meets the interface.

Review the existing task with `ai-harness validate-task --config configs/task.yaml` and compare against the official metric and split requirements. Use `ai-harness plugins` to check installed task plugins. Then run `ai-harness attach --local-only --task-config configs/task.yaml`, adding `--plugin <plugin_id>` when required. The local-only path leaves existing files intact, including agent instructions, and reports preserved paths. Read the generated .agents/rules/harness.md or .agents/skills/harness/SKILL.md explicitly when the project keeps its own AGENTS.md. Review existing guidance for drift.

### Bootstrap a new task

1. Extract data into a dedicated directory with a single training table and optional test and sample submission tables. Read the rules and write the [structured local description](../README.md#initialize-from-extracted-data). Supply **Primary Metric** explicitly. Include **Group Column** where examples from the same group must stay together, and **Optimization Direction** when useful. The context argument is a file path. The agent is responsible for reading any URL and interpreting prose.
2. Run `ai-harness onboard --mode bootstrap --dataset dataset --context docs/TASK.md`. Review the proposed fields, sources, folds, files to create and preserved paths. A missing or inconsistent contract returns REVIEW_REQUIRED and exit code 2. No managed files are published by this preview.
3. For supported single-target classification or regression, run `ai-harness-bootstrap --project-root . --dataset dataset --context docs/TASK.md` after reviewing the proposal. This creates the task, baseline, split map, manifest, local prompts and guidance. If the inputs changed, preview again. Existing task, baseline, split or manifest files stop creation. Use an explicit [task contract](TASK_SPEC_TEMPLATE.md) for time-based validation, multi-target output, custom mapping or a dedicated plugin.

### Review and approval

A generated config is a draft. A successful validate-task checks its structure. The agent must compare the actual task, validation and output requirements to the competition rules.

1. Run `ai-harness-agent context` and, only if needed, `ai-harness-agent start-session --goal "Review and establish a baseline" --max-experiments 1`.
2. Run `ai-harness validate-task`. Review task and metric with the user, then request confirmation using `ai-harness-agent act --action confirm_task_spec`.
3. Run `ai-harness-agent act --action inspect_data_readiness`, review the issues and split assumptions, then use `ai-harness-agent act --action confirm_data_risks`.
4. Run `ai-harness-agent act --action run_smoke_test --config-path configs/exp000_baseline.yaml` for the proposed baseline. On success, check backend, budget and consent before using `run_full_validation` with the same config.
5. Review the verified full result. When the result is appropriate as a reference, use `ai-harness-agent act --action establish_baseline_anchor --baseline-id exp000_baseline`. For an existing pipeline substitute its actual config path and experiment ID.

At **each** pause, stop. A Bridge action with `observation.status=PAUSED_FOR_APPROVAL` returns exit code 2. Ask the user about the specific action. Resume only after permission with `ai-harness-agent approve --session-id <session-id>`. A usage error can also return 2, so automation must check the JSON status. A failed action returns 1. Never infer confirmation from session start, a valid task or a completed baseline run.

---

## 4. Agent Bridge CLI Reference

AI assistants interact with the harness through `tools/agent_bridge_cli.py` (`ai-harness-agent`):

### Querying Context HUD
```bash
# Retrieve compressed task summary, current stage, best CV score, and UCB recommendations
ai-harness-agent context

# Retrieve context in JSON format (useful for parsing recommended branches)
ai-harness-agent context --format json
```

### Managing Work Sessions
```bash
# Start a session with experiment and runtime budgets
ai-harness-agent start-session --goal "Improve primary validation metric" --max-experiments 3
```

### Executing Actions
All actions are executed using the `act` subcommand. Prefer **flat flags**
(`--exp-id`, `--config-path`, `--branch`, … — kebab-case maps to snake_case
params). On **PowerShell, never inline JSON** (`--params '{...}'` breaks under
PowerShell quoting): save params to a UTF-8 JSON file and pass `--param-file`.

```powershell
# 1. Create a child experiment from a parent node
ai-harness-agent act --action create_experiment --branch feat --descriptor stemming_clean --parent-id exp000_baseline

# 2. Inspect diagnostics and error slices of a parent run
ai-harness-agent act --action inspect_diagnostics --exp-id exp000_baseline

# 3. Promote an experiment to the candidate pool
ai-harness-agent act --action promote_candidate --exp-id exp001 --name candidate_v1

# 4. Synthesize an ensemble from candidates (complex params -> --param-file on PowerShell)
#    synthesize.json: {"name": "ens_v1", "candidates": ["candidate_v1", "candidate_v2"]}
ai-harness-agent act --action build_ensemble --param-file synthesize.json

# 5. At final submission cutoff/endgame, freeze a final candidate (requires user approval)
ai-harness-agent act --action freeze_candidate --user-approved --slot-1-id candidate_v1 --notes "Best validation score"
```

Do not freeze candidates because the public score is high, recent experiments plateaued,
the day ended, or the daily quota is exhausted. While a competition is open, keep
research and validation active; see the [competition research protocol](competition_research_protocol.md).

> Smoke tests always run locally (`run_smoke_test`, single fold) even in
> backend-locked workspaces; full validation dispatches through the task's
> declared execution backend (`run_full_validation`). Session budgets
> (`--max-experiments`, `--max-gpu-hours`, `--max-cloud-runs`) are tracked per
> `BridgeSession`.

---

### Run and monitor Colab from the agent CLI

Use an attached workspace, an active agent session and an authenticated
Colab CLI. From the workspace root, check the provider and config first.

```bash
ai-harness cloud preflight --provider colab --config configs/exp000.yaml
```

Review the data fingerprint and task code before upload. Only with explicit
permission for that data, run `ai-harness cloud consent --provider colab --confirm-upload`
and repeat preflight. For a task configured for Colab, the following example
uses a local smoke test and one CPU session for full validation.

```bash
ai-harness-agent act --action run_smoke_test --config-path configs/exp000.yaml
ai-harness-agent act --action run_full_validation --config-path configs/exp000.yaml --gpu CPU
ai-harness-agent act --action wait_cloud_job --job-id <job_id> --timeout-seconds 1800
ai-harness-agent act --action inspect_cloud_job --job-id <job_id>
```

For an unlocked task with another default, add `--backend colab` to
`run_full_validation`. Omitting `--gpu` on Colab requests T4. Use `--gpu L4` to request L4 explicitly.
The harness never switches accelerators automatically after a failed allocation. Keep the host
worker running. The harness owns session provisioning, staging, execution,
download, cleanup and verification. Built-in models need no notebook or
provider script. Custom training logic still belongs in the task.

Use the harness job ID from `observation.data.job_id`. Dispatch success
means the job started. After waiting, check `observation.data.job` for
`status=COMPLETED`, `artifact_identity_verified=true` and the separate
`audit_passed` result. If still running, wait again. If failed, inspect
`error_message` and the workspace-relative `log_file` before retrying.
A verified first root baseline can pass validation without a comparison.
This establishes neither a gain nor submission permission.

### Binary threshold recommendations

`optimize_threshold --exp-id <exp> --metric f1` reads a verified completed full
run's selected input variant. It requires a single binary target, declared
classes, and `proba_<target>` / `classes_<target>` metadata. Supported metrics
are `f1`, `accuracy` (`acc`), and `kappa` (`cohen_kappa`). Other metrics and
regression/multiclass tasks are rejected rather than converted to another task.

The positive class is the last declared class; the action locates its actual
probability column by label, even if the model's column order differs. The
observation includes `target`, `positive_class`, `selection_variant`, and
`n_samples`. Apply `best_threshold` to that positive-class probability in a new
prediction artifact. This action only recommends a threshold and does not edit
completed evidence or replace the task's official validation metric.

### Best leaderboard submission

`ai-harness submission latest <competition>` selects the best finite public
score using the active task's `direction`. For a different competition, pass
`--direction minimize` or `--direction maximize` explicitly. The Python API
accepts the same override: `tracker.latest(competition, direction="minimize")`.
The JSON reports `direction` and `direction_source`; without a configured task,
the compatibility default is maximize.

## 5. Model Execution and Probes

Experiment pipelines are executed using `harness.runner` (`ai-harness-run`):

### Fast Single-Fold Debug Probe (Fold 0)
Always run a debug probe before launching full validation:
```bash
ai-harness-run --project-root . --config configs/exp001_feat_stemming_clean.yaml --debug --fold 0
```
This runs a fast check on fold 0 with a capped subsample to verify syntax, pipeline transformations, and loss stability. Probe outputs are stored under `probes/<exp_id>/` and never pollute the official leaderboard.

### Custom script and pipeline scope

Each child reads `harness.script_validation.load_validation_manifest()` (the path is
also in `HARNESS_VALIDATION_MANIFEST`). Its `partitions` list the exact `fold`,
`train_ids` and `validation_ids` to execute. Probe sampling is already applied.
Train only on these training IDs and output exactly one OOF row per validation ID.
This applies to single-fold smoke, bounded probes, full CV, external holdout and
expanding time-series validation. Load task-specific training/dev data as declared
by the task; a holdout dev dataset may be separate from train.

`HARNESS_RUN_KIND`, `HARNESS_SELECTED_FOLDS` (JSON) and `HARNESS_SAMPLE_LIMIT`
provide summary scope. `splits.tsv` retains the complete fold map for full-CV
compatibility; `-1` marks training-only rows. Do not use all its fold values as a
probe execution loop. Scripts that return full-CV output for a single-fold probe
are rejected rather than recorded as a successful smoke test.

### Full Cross-Validation
Once the probe passes cleanly, run full multi-fold validation:
```bash
ai-harness-run --project-root . --config configs/exp001_feat_stemming_clean.yaml
```
This computes full out-of-fold predictions, writes `metrics.json`, produces `DIAGNOSTICS.md`, generates `EXPERIMENT_CARD.md`, and updates the Solution Tree.

### Multi-Stage Pipeline Execution (train / blend / stack)
When a hypothesis needs several sequential subprocesses — e.g. train model A, train
model B, blend, then fit a stack — declare `execution.mode: pipeline` instead of a
single `entrypoint`. The harness runs each stage as an audited subprocess, in order,
sharing the experiment directory so later stages can read artifacts written by earlier
ones. This replaces the pattern of hand-writing one monolithic orchestration script
outside the harness, which bypassed the per-stage audit trail.

```yaml
experiment:
  approach: custom_script   # or "script"
execution:
  mode: pipeline
  pipeline:
    - name: train_a
      entrypoint: src/train_a.py
      args: [--fold, 0]
    - name: blend
      entrypoint: src/blend.py
```

A simpler form (names derived from the script stem, no per-stage args) is also
accepted:

```yaml
execution:
  mode: pipeline
  entrypoints: [src/train_a.py, src/blend.py]
```

Behavior and guarantees:
- **Sequential, shared dir.** Stages run in config order; each writes into the shared
  experiment directory (or `HARNESS_STAGE_DIR`). The last stage must produce
  `oof_predictions.csv` (and optionally `test_predictions.csv`), which the harness
  verifies exactly as for `mode: script` before finalizing.
- **Per-stage audit trail.** Every stage's stdout/stderr is captured to
  `stages/<name>.log`; per-stage exit code, duration, and log path are recorded in
  `stage_manifest.json` (persisted even when a stage fails).
- **Stage env vars.** In addition to the usual `HARNESS_*` env vars, each stage receives
  `HARNESS_STAGE_NAME`, `HARNESS_STAGE_INDEX`, `HARNESS_STAGE_TOTAL`, and
  `HARNESS_STAGE_DIR`.
- **Fail-fast.** The first non-zero stage exit stops the pipeline and raises a
  `RuntimeError` naming the failed stage and its stderr. Later stages do not run.
- **Back-compat.** `execution.mode: script` (single `entrypoint`) is unchanged.
- **Audit gate.** After the stages complete, the harness verifies
  `stage_manifest.json` is complete and consistent (stage count, all exit codes 0,
  index order 0..N-1, and every per-stage log present) before finalizing; any
  inconsistency raises an audit error.

**Valid `approach` × `mode` combos** (the runner rejects incompatible pairs at
dispatch — see `runner._execute_run`). The critical rule for pipelines:

| `execution.mode` | required `experiment.approach` |
|---|---|
| `pipeline` | `custom_script` or `script` (any other approach is rejected) |
| `script` | any approach |
| `built_in` | `ml_classical`, `ml`, `dl`, `llm_peft`, or `llm_prompt` |

So a pipeline config **MUST** set `experiment.approach: custom_script` (or `script`).

> [!TIP]
> Start from the **pipeline template** (`configs/pipeline_template.yaml`) — copy it
> to `configs/exp<NNN>_<branch>_<descriptor>.yaml`, replace every `[CUSTOMIZE]`
> marker, and write one script per stage under `src/` (scaffolds in the
> framework's `templates/pipeline/`). `ai-harness validate-task` warns if
> `train_path` /
> `target_column` still carry a placeholder token (uncustomized template).

---

## 6. Pre-Submission Audit Gate

Before submitting predictions to an external platform or client, run the deterministic pre-submission audit gate:

```bash
ai-harness-audit --submission-file .ai-harness/artifacts/<task-id>/<exp_id>/test_predictions.csv --task-config configs/task.yaml
```

The audit checks:
- Prediction file existence and non-zero byte size.
- Exact instance count matching the test dataset.
- Exact row ID alignment with zero null or duplicate keys.
- Proper probability range constraints $[0, 1]$ or class label validity.
- Complete absence of evaluation labels or leakages.

## Bounded default HUD and detailed inspection

Default Markdown context is capped at exactly 4,000 characters, including headings,
separators and the final newline. It reserves space in this order: objective and
session/task state; blockers and locks; machine-verified incumbent metrics; latest
probe/unresolved result; compact permitted actions. Large diagnostics and lists
show omission counts and a truncation marker. Unverified notes and external
leaderboard feedback remain labeled separately from verified local evidence.

Use `ai-harness-agent context --format json`, `inspect_experiment`,
`inspect_diagnostics`, research inspection actions and `RESEARCH_PROGRESS.md` for
details. The compact renderer does not mutate context or state, suppress fatal
state corruption, or relax approval/backend policy. Character count is exact;
"about 1,000 tokens" remains a tokenizer-dependent target.
