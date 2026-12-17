# ai-harness

Modular experimentation harness and dashboard for competitive machine learning and data science projects (Kaggle, Codabench, DrivenData, and academic benchmarks).

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dashboard](https://img.shields.io/badge/Dashboard-React%20%2B%20Vite-purple.svg)](dashboard/)

## Overview

ai-harness provides experiment tracking, validation orchestration, and agent integration for competitive data science workflows. It connects local runs, cloud GPU execution (Colab, Modal, Kaggle), and AI coding assistants (Antigravity, Codex, Claude Code) through a structured solution tree and verification gates.

The core runtime is task-agnostic. Task-specific data loading, model architectures, and competition metrics are loaded via standalone task adapters.

> **Scope Notice**: Competition-level validation currently covers **NLP / Text** tasks. **Tabular already has implemented and locally tested execution paths**: native categorical handling, scikit-learn pipelines, LightGBM, and XGBoost, including regression/classification integration tests. Tabular competition-level generalization is still unverified; Vision, Audio, and Multimodal remain experimental roadmap work. Local engineering tests and competition results are separate evidence.

**Starting with an existing competition?** See [Quick start](#quick-start). Run `ai-harness onboard --project-root <competition-dir>` before creating a task. The agent interprets the competition rules and chooses experiments. The harness tracks execution, approvals and evidence.

### Agent research continuity

The harness preserves proposals, decisions, execution observations, and restart
checkpoints across sessions. Read `ai-harness-agent context`, search older work with
`search_research_memory`, and use `review_hypothesis` before implementation. Exact
declared configuration repeats require a `revisit_reason`; related approaches get
an advisory comparison. Plateau triggers reassessment against the comparable
incumbent and verified diagnostics, without automatically freezing the task.
See [the research continuity protocol](docs/research_continuity.md) and
[runtime extensions](docs/runtime_extensions.md).

On Windows PowerShell, put action parameters in a UTF-8 JSON file to avoid shell
quoting ambiguity:

```powershell
ai-harness-agent --project-root . act --action record_research_checkpoint --param-file checkpoint.json
ai-harness-run --project-root . --config configs/exp012_loss_weighted.yaml --debug --fold 0 --unbuffered
```

Fold progress is always flushed to stdout and `run.log`. `--unbuffered` additionally
flushes redirected Python stdout/stderr; managed Python subprocesses use `-u`.

## Quick start

For a local walkthrough, [replay 12 synthetic agent episodes](examples/interactive_agent/README.md).
Use the CLI to find a group that regresses even though the average improves.

### CLI Installation

Install globally using `uv` (recommended):

```bash
uv tool install git+https://github.com/taitran501/ai-harness.git
```

Or install in your active Python environment:

```bash
pip install git+https://github.com/taitran501/ai-harness.git
```

For local development:

```bash
git clone https://github.com/taitran501/ai-harness.git
cd ai-harness
pip install -e .
```

### Start in the competition directory

Leave the framework checkout. In the directory containing the competition data or code, run the read-only inventory first.

```bash
ai-harness onboard
```

You can give any coding agent this instruction, including one with no prior history.

> Run ai-harness onboard in my competition directory. Tell me what is tracked, which results are external and what information is missing. Preserve existing code and splits. Review the rules before proposing a task. Ask before using cloud resources or submitting anything.

| Your starting point | Next step |
|---|---|
| Only monitor existing outputs | Run `ai-harness onboard --mode observe` once or add `--watch 10` for updates every ten seconds. No attachment required. |
| Existing training code | Run `ai-harness onboard --mode integrate` for discovered entrypoints and an adapter config fragment. [Review the script interface](docs/agent_workflow.md#custom-script-and-pipeline-scope) before using it. |
| Already attached | Run `ai-harness-agent context` and read the verified state in the task’s RESEARCH_PROGRESS.md. Resume the active session. |
| Existing configs/task.yaml | Run `ai-harness validate-task --config configs/task.yaml`. After reviewing it, use `ai-harness attach --local-only`. |
| Only a dataset | Preview a new task as described below. |

Observation reads numeric values in `metrics.json` under outputs, results and runs, up to two subdirectories deep. Use `--metrics-dir <directory>` to select another workspace directory. These snapshots stay **unverified**. The observer never imports them or starts training.

### Initialize from extracted data

Place a training table in `dataset/` and write a local `docs/TASK.md` using the official rules. For example, a classification task might use these fields.

```markdown
# Competition: Passenger survival
**ID Column**: PassengerId
**Target Column**: Survived
**Primary Metric**: accuracy
**Task Type**: binary_classification
**Modality**: tabular
```

```bash
ai-harness onboard --mode bootstrap
```

Review the proposed target, metric, direction, grouping, folds and file list. If the command returns `REVIEW_REQUIRED`, resolve the uncertainty first. For time-based splits, multiple targets or custom scoring, use a [declarative task contract](docs/TASK_SPEC_TEMPLATE.md). Once satisfied, initialize the new workspace.

```bash
ai-harness-bootstrap --project-root .
ai-harness validate-task
ai-harness-agent context
```

Bootstrap creates a draft task, a baseline config, splits, project manifest and local guidance. It preserves existing files and leaves global skills and host hooks alone. The normal `attach` command can install those integrations. Use `attach --local-only` for an existing task when you want only missing workspace files.

### Run a managed experiment

Start a session only when there is no active session. Follow the [review and approval sequence](docs/agent_workflow.md#review-and-approval) before training.

```bash
ai-harness-agent start-session --goal "Establish a local baseline" --max-experiments 1
ai-harness-agent act --action confirm_task_spec
```

When an action returns `PAUSED_FOR_APPROVAL`, wait for the user. Read `observation.status` in the JSON response. After the reviews, use the generated `configs/exp000_baseline.yaml` for the smoke test. Open the managed dashboard with `ai-harness-dashboard`.

### Diagnose before you dispatch (recommended first step for agents)

Run one command to get install + workspace + cloud health as JSON:

```bash
ai-harness status              # JSON (default)
ai-harness status --markdown   # human-readable summary
ai-harness status --no-cloud   # skip cloud checks (offline-friendly)
```

The `artifacts` section separates **verified** runs from two failure classes an
agent can act on differently:

- `drifted_repairable` — artifact file bytes changed after the run (a hash
  mismatch). `ai-harness repair --check` previews the fix; a `repair_hint`
  string tells the agent to run it.
- `unverifiable` — an identity/structural problem (missing manifest, identity
  mismatch) that `repair` will **not** fix.

```json
"artifacts": {
  "runs_total": 26, "verified": 0,
  "drifted_repairable": 21, "unverifiable": 5,
  "repair_hint": "21 run(s) have artifact hash drift — ai-harness repair --check ..."
}
```

If a Kaggle kernel fails, inspect its state **without re-dispatching** (no new push, no quota burned):

```bash
ai-harness kaggle status <owner/kernel-slug>   # current state
ai-harness kaggle log    <owner/kernel-slug>   # failure traceback/stderr
ai-harness kaggle output <owner/kernel-slug>   # list output files
```

Preview a cloud dispatch without pushing anything:

```bash
ai-harness-run --config configs/exp001.yaml --backend kaggle --dry-run
```

If a completed run's artifacts drift after the fact (an artifact file was edited,
re-imported from cloud, or a file went missing), `validate_run()` raises
"Artifact hash mismatch" and the run becomes invisible to the research memory and
dashboard. Re-seal the manifest's per-file hashes from the bytes on disk — repair
touches **only** the `files` hash map, never run identity (run_id, exp_id,
task/data/split/config sha256):

```bash
ai-harness repair --check          # report drifted / unverifiable runs, write nothing
ai-harness repair --all            # re-seal every drifted run
ai-harness repair --exp exp013     # re-seal a specific run
ai-harness repair --check --json   # machine-readable report
```

`--check` distinguishes *drifted* runs (repairable: file bytes changed or a
declared file is missing) from *unverifiable* runs (identity mismatch, missing
manifest — repair will not help those).

## Features

| Component | Description |
|---|---|
| **NLP Transformer Core** | Pretrained encoder fine-tuning (DeBERTa, RoBERTa, ModernBERT), LoRA/QLoRA via Unsloth, and LLM prompting |
| **Validation Protocols** | Stratified, grouped, and time-series cross-validation with debug probe runs (`--debug --fold 0`) |
| **Solution Tree (AIDE)** | Lineage DAG tracking with Upper Confidence Bound (UCB) next-step exploration recommendations |
| **SWE-bench Style Audit** | Deterministic pre-submission audit gate preventing metric leakage and corrupted artifacts |
| **Execution Backends** | Run locally or dispatch to Colab, Modal and Kaggle through the harness |
| **Interactive Dashboard** | React + Vite UI for tracking iterations, visualizing tree lineages, and inspecting metrics |

## Repository structure

```text
ai-harness/
├── harness/           # Core runtime, runner, and plugin API
├── tools/             # Agent bridge, dashboard, and CLI entry points
├── dashboard/         # React dashboard source
├── configs/           # Reference task and experiment configurations
├── examples/task_plugin/  # Example competition adapter
└── docs/              # Workflows, contracts and verification guides
```

## License

This project is licensed under the [MIT License](LICENSE).
