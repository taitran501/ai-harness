# AGENTS.md — Canonical Assistant Context & Navigation Map

Canonical context file for AI coding assistants (Antigravity, OpenAI Codex, Claude Code, Cursor).

> **Read this file like a table of contents.** Detail lives in `docs/` and task skills. This file stays lean (~100 lines) per OpenAI's [harness-engineering](https://openai.com/index/harness-engineering/) practice to maximize task context economy.

> [!IMPORTANT]
> **Implementation and Verification Scope**
> Competition-level verification currently covers **NLP / Text** tasks (sequence classification, transformer fine-tuning, prompt evaluation).
> **Tabular has implemented and locally tested paths** for categorical handling, scikit-learn pipelines, LightGBM, and XGBoost; its performance remains unverified in competitive conditions. **Vision, Audio, Multimodal** remain experimental WIP / Roadmap.

---

## 1. Documentation & Architecture Map

- **[docs/architecture.md](docs/architecture.md)** — 3-layer architecture, decoupling, and empirical evolution roadmap.
- **[docs/agent_workflow.md](docs/agent_workflow.md)** — Full 8-phase workflow, detailed CLI guides, agent conventions, and multi-stage pipeline execution (`execution.mode: pipeline`, for train/blend/stack with per-stage audit trail).
- **[docs/research_continuity.md](docs/research_continuity.md)** — Durable research memory, novelty review, restart checkpoints, and stagnation reassessment.
- **[docs/competition_research_protocol.md](docs/competition_research_protocol.md)** — Active-competition objective tracking, orthogonal exploration, quota use, and endgame-only freezing.
- **Antigravity skill** — Generated from `harness/skill_injector.py` into `.agents/skills/harness/SKILL.md` and the global skills directory; invoke `/harness` at competition start/resume, after results, and before candidate decisions. The Context HUD repeats the directive at those decision points.
- **[docs/research_trace.md](docs/research_trace.md)** — Insight IDs, bounded probe plans, per-insight lessons, lineage, and resume triage.
- **[docs/episode_comparison.md](docs/episode_comparison.md)** — Compare verified runs with `compare_experiments`, then inspect a validation ID with `inspect_episode`.
- **[docs/changes/](docs/changes/README.md)** — Per-change documentation (one file per change/PR: why/what/approach/evidence/impact). The **active** change log — write a new file here for every framework-repo change, before committing.
- **[docs/WORK_LOG.md](docs/WORK_LOG.md)** — Historical development journal (**ARCHIVED** 2026-10-17, read-only). New changes go to `docs/changes/`; do not append here.
- **[docs/CORRECTNESS_CONTRACT.md](docs/CORRECTNESS_CONTRACT.md)** — Schema v2 rules, immutable runs, and verification gates.
- **[docs/TASK_SPEC_TEMPLATE.md](docs/TASK_SPEC_TEMPLATE.md)** — Declarative `configs/task.yaml` specification schema.
- **[docs/plugin_architecture.md](docs/plugin_architecture.md)** — Pluggable task adapters, registration, and discovery.
- **[docs/kaggle_execution.md](docs/kaggle_execution.md)** — Kaggle CLI setup, data mounts, dependency policy, polling, and verified artifact import.
- **[docs/DESIGN_single_install.md](docs/DESIGN_single_install.md)** — Single-install architecture: one canonical framework checkout shared by all workspaces, `HARNESS_FRAMEWORK_DIR` resolution, and how sync/status behave under it.
- **[docs/prompts/README.md](docs/prompts/README.md)** — Prompt library across onboarding, iteration, and ensembling phases.

---

## 2. System Layers & Working Principles

```text
Assistant / Engineer (Layer 1)  ──>  Agent Bridge (Layer 2)  ──>  Harness Runtime (Layer 3)
(Scientific hypotheses, review)     (Context HUD, session gates)    (Runner, DAG, audit gates)
```

1. **Non-Prescriptive Autonomy**: In the AIDE/Agentic ML paradigm, the assistant is the scientist. The harness is an execution and audit layer—it **never hardcodes feature preprocessing** (e.g. forced scalers) or constrains model architectures.
2. **Context Economy**: Never print or dump raw datasets into prompt memory. Use `ai-harness-agent context` for compressed HUD state (~1k tokens).
3. **Attributable Interventions**: Change one scientific mechanism against a fixed comparable control. A mechanism can require coordinated implementation changes; document confounders and use ablations where needed. Predeclare a structured decision rule and bounded probe before execution. Tiny parameter changes, changed rows and prediction diversity do not establish improvement.
4. **Fast Probes Before Full Runs**: Always verify with a single-fold smoke test (`--debug --fold 0`) before committing full multi-fold compute.
5. **Immutable Evidence**: Full runs under `.ai-harness/artifacts/<task-id>/<exp_id>` are strictly immutable. Never mutate completed evidence folders.
6. **Research Continuity**: After restart/compaction, derive verified outcomes from the Context HUD and `RESEARCH_PROGRESS.md`; treat unverified prose as hypotheses. Recover prior work with `search_research_memory`, `review_hypothesis`, and `trace_research_insight`; preregister probes and link `research.insight_id`. Record decisions and checkpoints after results. An intentional repeat needs `revisit_reason`; related approaches need a mechanism comparison. Carry forward the user's latest objective and corrections as constraints. A plateau calls for a new direction, never automatic freeze.
7. **Written Progress**: Record research notes after meaningful observations/results and before stopping. The harness generates task-level `RESEARCH_PROGRESS.md`; its path is in the context HUD. Read verified state in its resume section after restart; ungrounded checkpoint narratives and insights are quarantined from default resume context. Never infer model architectures, capabilities, or scores from unverified agent notes or quarantined legacy entries; retrieve relevant historical prose only for review and treat it as a hypothesis until verified. For framework-repo code changes, document them in `docs/changes/` (one file per change, from `docs/changes/_TEMPLATE.md`) and add a row to the `docs/changes/README.md` index before committing. `docs/WORK_LOG.md` is now a read-only archive (no new entries).
8. **Execution Backend Policy**: A task contract may declare `execution: {backend: kaggle, locked: true}`. `run_full_validation` resolves the backend as explicit `--backend` param > `execution.backend` > `local`; when locked, other backends are rejected (`Backend lock violation`). Smoke tests/probes always run locally. When updating a competition workspace after a framework release, use `ai-harness sync` instead of hand-written multi-step sync prompts.
9. **Single-Install Framework**: All workspaces share ONE canonical framework checkout located by `HARNESS_FRAMEWORK_DIR` (falling back to a legacy per-workspace `<workspace>/ai-harness` clone only until migrated). `import harness` therefore always resolves to the same code, eliminating cross-workspace drift and the re-exec tax. Under single-install, `ai-harness sync` pulls the shared checkout but does **not** retarget the global editable install per workspace; `ai-harness status` reports a `framework` section (`single_install` flag + stale-install advisory). Remote dispatch bundles `harness/` from the installed (canonical) source, so cloud runs are unaffected.
10. **Competition Research Never Freezes Early**: Keep competition research active through the official submission cutoff/endgame. A high score, plateau, session boundary, exhausted daily quota, or a candidate marked “best” is not a stop signal. After three comparable non-improvements, the runtime pauses promotion/submission until supported evidence, but competition workspaces may continue full validation when each run links a new or reviewed insight, probe plan, and registered decision rule. Keep candidates provisional; do not recommend or invoke `freeze_candidate` before the final submission cutoff/endgame. If the user withdraws earlier, record a withdrawal/pause, not a competition freeze. See [docs/competition_research_protocol.md](docs/competition_research_protocol.md).
11. **Metacognition & Periodic Retrospectives**: Read the Macro Hypothesis Map at start/resume. Classify insights with `family_id` and preserve provenance with `source_refs`. After five verified full-run results or a new stagnation pause, use `get_macro_hypothesis_map` and `record_macro_review` to cite evidence, compare broad mechanisms, name the highest-priority untouched direction and justify a bounded orthogonal next probe. Complete a required retrospective, then resume the competition loop; it is a review checkpoint, not a terminal state. Support is mechanism-specific; exhaustion requires documented scope, stop and revisit conditions. See [docs/research_continuity.md](docs/research_continuity.md).
12. **Authority Boundary & Preflight Governance**: Cloud runs and submissions must go strictly through harness dispatch (`run_full_validation` / `SubmissionGate`). Never write ad-hoc Python scripts or invoke raw provider APIs (e.g. `kaggle.api...`) to bypass the framework; unexplained external submissions lock the workspace (`UNEXPLAINED_EXTERNAL_DISPATCH`). Run `candidate_preflight` before promotion to verify behavioral diversity; candidates with Spearman rho >= 0.995 against the incumbent are flagged as near-duplicates and prohibited from burning daily quota without verified paired out-of-fold gain. **Candidate Citation Mandate**: Before proposing a blend, temperature tuning, or submission candidate in conversation, cite a verified `preflight_id` and validate it with `validate_candidate_pitch`. Never pitch a rho >= 0.995 near-duplicate without verified paired OOF gain; rank similarity alone does not establish why a score changed.

13. **Active Competition Continuation**: When asked to continue submissions, refresh the official competition state, preserve the user's current target, and keep researching through the final submission cutoff/endgame. A supported local-CV candidate permits promotion; it does not end exploration or justify freezing the portfolio. Use the daily quota for distinct, evidence-backed candidates when directed, not a grid of near-duplicate variants. Never bypass harness dispatch or present a public-LB score as proof of local causality.

14. **Workspace Confinement & Anti-Dredging**: Absolutely do not traverse or inspect `<appDataDir>\brain\<other-conversation-id>` or old chat transcripts. Consume context strictly through `ai-harness-agent context` and files inside the active workspace root. This is a prompt rule; the IDE/OS tool sandbox must also restrict filesystem access to the active workspace.
15. **Understand Intent Before Implementing**: When asked to support, cover, or add a capability, clarify the actual goal and audit existing state first. The request may mean unlocking existing code via schema/scope extension, building a full implementation with new dependencies, or providing an example. Prefer the minimal change that achieves compatibility. The harness is non-prescriptive; task-specific models and heavy dependencies belong in task plugins or user environments, not the core. When scope is ambiguous, state your interpretation or ask before building.

---

## 3. Essential CLI Commands

When asked to connect a competition, run `ai-harness onboard --project-root <competition-dir>` first. Use `--mode observe` for read-only monitoring, `--mode integrate` to review a script adapter, or `--mode bootstrap` to preview a new task. Keep existing splits and user files. Follow [review and approval](docs/agent_workflow.md#review-and-approval) before managed training. Resume an attached project through context. Keep external scores unverified.

```bash
# In the competition directory, review an existing task and attach missing workspace files
ai-harness validate-task --config configs/task.yaml
ai-harness attach --local-only --project-root . --task-config configs/task.yaml
ai-harness-agent --project-root . context

# Update the shared framework (canonical single-install, or legacy workspace clone)
ai-harness sync --project-root .
# In single-install (HARNESS_FRAMEWORK_DIR set) this pulls the canonical
# checkout and re-attaches; it does NOT retarget the global editable install.

# Start session & run experiments (flat CLI flags avoid PowerShell JSON escaping errors)
ai-harness-agent --project-root . start-session --goal "Improve metric" --max-experiments 3
ai-harness-agent --project-root . act --action create_experiment --branch feat --descriptor v1
ai-harness-agent --project-root . act --action get_next_experiment_id

# Execute smoke test & full cross-validation
ai-harness-run --project-root . --config configs/<exp_config>.yaml --debug --fold 0
ai-harness-run --project-root . --config configs/<exp_config>.yaml

# Export Kaggle Code Competition offline submission notebook
ai-harness export-kaggle-notebook --exp-dir .ai-harness/artifacts/<task>/<exp_id> --output submission.ipynb

# Community discussions & submission auditing
ai-harness discussion list <competition> --sort-by hotness
ai-harness discussion view <topic_id>
ai-harness submission list <competition> --limit 5

# Codabench benchmark integration
ai-harness codabench status <submission_id>
ai-harness codabench download <submission_id> --output ./codabench_downloads

# Web dashboard
ai-harness-dashboard --project-root .
```

---

## 4. Pre-Push Quality Gates

Run before pushing changes to this repository:
```bash
python tools/run_tests.py                # Full suite (all modules must pass 100%)
python tools/run_tests.py --fast         # Fast tier during iteration (skips 4 slow pipeline modules)
python tools/run_tests.py --smoke        # <10s critical-invariants gate for rapid iteration
ruff check harness/ tools/ tests/   # Static gate (config: ruff.toml = F, E7, W605): undefined names, pyflakes, invalid escapes; E501 intentionally not gated
```

The suite is tiered: `--fast` runs everything except the four slow
full-pipeline modules (`test_kaggle_runtime`, `test_dashboard`,
`test_audit_gate`, `test_harness`); `--smoke` runs only the framework's
critical invariants (correctness contract, label-integrity audit,
anti-hallucination grounding gate, research-memory scope stability,
backend-lock policy) in ~2 s for instant feedback while iterating.
Always run the **full** suite before pushing; use `--fast` while
iterating; `--smoke` for a fast core sanity check. Shared workspace
fixtures live in `tests/fixtures.py` — reuse
`make_workspace()` / `workspace_with_repo_configs()` / `copy_repo_configs()`
instead of copy-pasting workspace setup into new test files.

**CI**: `.github/workflows/ci.yml` runs the ruff gate plus the `--fast` and
full tiers on Linux and Windows (Python 3.11) for every PR and push to
`main`. CI does not replace the local run: run the gates before pushing, and
keep a PR's checks green before merging. Tests must stay credential-free and
offline (localhost only); never add provider secrets to CI.

In a competition workspace with attached data:
```bash
ai-harness-run --config configs/<exp_config>.yaml --debug --fold 0  # Smoke probe validation
```
