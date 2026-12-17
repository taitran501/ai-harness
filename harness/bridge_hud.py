"""Pure context rendering and bounded HUD summaries for AgentBridge.

These helpers read verified state and format observations; they do not
execute actions, mutate sessions, or enforce approval gates.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from harness.state_store import StateIntegrityError

HUD_MAX_CHARS = 4000


def experiment_count(packet):
    """Use the same count at session start and on subsequent context reads."""
    hud = packet.get("competition_hud") or {}
    where = hud.get("where_am_i") or {}
    return int(where.get("total_experiments", hud.get("total_experiments")) or 0)


def _render_compact_context(packet, *, max_chars=HUD_MAX_CHARS):
    """Pure bounded rendering in policy priority order, without diagnostic dumps."""
    max_chars = max(0, min(int(max_chars), HUD_MAX_CHARS))

    def clip(value, budget, items=1):
        text = str(value if value is not None else "").replace("\r", " ").replace("\n", " ")
        marker = f"... [truncated; {items} items]"
        return text if len(text) <= budget else text[:max(0, budget - len(marker))] + marker[:budget]

    hud = packet.get("competition_hud") or {}
    session = packet.get("active_session") or {}
    memory = packet.get("research_memory") or {}
    gates = packet.get("gates") or {}
    where = hud.get("where_am_i") or {}
    objective = ["Goal: " + clip(session.get("goal") or packet.get("objective") or "Inspect verified task state", 430),
                 "Session: " + clip(session.get("session_id") or "none", 60) + " / " + clip(session.get("status") or "none", 40),
                 "Stage: " + clip(where.get("phase_title"), 80) + " / " + clip(where.get("mode"), 30)]
    blockers = []
    execution = packet.get("execution_config") or {}
    if execution.get("backend"):
        blockers.append("**Execution Backend**: `" + clip(str(execution["backend"]).upper(), 30) + "` "
                        + ("LOCKED; full runs use harness dispatch." if execution.get("locked") else "default"))
    frozen = bool(gates.get("freeze_locked") or gates.get("finalized"))
    if frozen:
        blockers.append("STOP_POLICY_TRIGGERED: FROZEN/FINALIZED; inspection and research only.")
    pending = session.get("pending_approval_action")
    if pending:
        blockers.append("PENDING USER APPROVAL: " + clip(pending.get("action"), 60) + " " + clip(pending.get("rationale"), 140))
    if memory.get("submission_pause"):
        blockers.append("STAGNATION_PAUSE: promotion/submission blocked; distinct preregistered research may continue.")
    report = packet.get("reconciliation_report") or {}
    if report.get("locked") or report.get("status") in {"locked", "blocked", "DISCREPANCY_DETECTED"}:
        blockers.append("UNEXPLAINED_EXTERNAL_DISPATCH: reconcile external submissions before dispatch.")
    if report:
        display = clip(report.get("status"), 45)
        if report.get("reason_code"):
            display += " / " + clip(report["reason_code"], 55)
        blockers.append(f"Reconciliation Status: `{display}`; Last checked: `{clip(report.get('checked_at'), 40)}`; "
                        f"Provider submissions: `{clip(report.get('provider_submissions_count', 'unknown'), 20)}`")
    active = hud.get("what_is_blocking_me") or []
    ordered = [b for b in active if isinstance(b, dict) and str(b.get("severity", "")).lower() in {"fatal", "error", "critical"}]
    ordered.extend(b for b in active if b not in ordered[:5])
    for blocker in ordered[:4]:
        if isinstance(blocker, dict):
            blockers.append(clip(blocker.get("code") or blocker.get("id") or blocker.get("severity"), 60) + ": "
                            + clip(blocker.get("affected_id") or blocker.get("exp_id") or blocker.get("id"), 50) + " "
                            + clip(blocker.get("title"), 80) + " " + clip(blocker.get("message"), 180))
        else:
            blockers.append(clip(blocker, 240))
    if len(active) > 4:
        blockers.append(f"... [truncated; {len(active) - 4} items]")
    objective.append(f"Experiments: {experiment_count(packet)} / Verified full runs: "
                     + clip(memory.get("verified_run_count", "unknown"), 20))
    adoption = adoption_gate_lines(packet.get("workspace_hygiene"), experiment_count(packet))
    if adoption:
        blockers.append(clip(" ".join(adoption), 250))
        blockers.append("AI_HARNESS_ALLOW_MANUAL=1 is a human-only override.")
    incumbent = packet.get("validated_incumbent") or {}
    if incumbent and incumbent.get("evaluation_id"):
        incumbent_text = ("Verified incumbent: " + clip((incumbent.get("evidence_ref") or {}).get("id"), 100)
                          + "; metric=" + clip(incumbent.get("primary_metric") or incumbent.get("metric"), 40)
                          + "; score=" + clip(incumbent.get("score"), 40) + "; evaluation=" + clip(incumbent.get("evaluation_id"), 70))
    else:
        incumbent_text = "Verified incumbent: unknown (no current machine-verified incumbent)."
        gates = packet.get("gates") or {}
        anchor = gates.get("baseline_evidence") if gates.get("baseline_locked") else None
        if isinstance(anchor, dict) and anchor.get("score") is not None:
            incumbent_text = ("Verified incumbent: none promoted yet. Comparable control: locked baseline anchor "
                              + clip(anchor.get("exp_id") or gates.get("baseline_exp_id"), 100)
                              + "; metric=" + clip(anchor.get("primary_metric"), 40)
                              + "; score=" + clip(anchor.get("score"), 40)
                              + ". Compare candidates against it under a registered decision rule.")
    results = memory.get("unreviewed_results") or memory.get("recent_results") or []
    latest = []
    if results:
        row = results[-1]
        latest.append("Unresolved/full-run result: " + clip(row.get("exp_id"), 90) + "; score=" + clip(row.get("score"), 40)
                      + "; evidence=" + clip(row.get("evidence_status") or "verification required", 70))
    probe = packet.get("latest_probe")
    if probe:
        latest.append("Latest probe (partial evidence): " + clip(probe, 230))
    diagnostic = (packet.get("ucb_recommendation") or {}).get("diagnostic_cue")
    if diagnostic:
        latest.append("Diagnostic: " + clip(diagnostic, 160))
    checkpoint = memory.get("latest_checkpoint") or {}
    if checkpoint:
        latest.append("Unverified Agent Notes: " + clip(checkpoint.get("conclusion"), 140))
    for row in (memory.get("research_frontier") or [])[:1]:
        latest.append("frontier: " + clip(row.get("insight_id"), 55) + "; " + clip(row.get("status"), 55))
    diagnostics = packet.get("parent_diagnostics_bottlenecks") or []
    if diagnostics:
        latest.append(f"... [truncated; {len(diagnostics)} diagnostic items]; use inspect_diagnostics.")
    if packet.get("recent_submissions"):
        latest.append(f"External leaderboard feedback: {len(packet['recent_submissions'])} records; separate from local CV.")
    rejections = packet.get("recent_gate_rejections") or []
    if rejections:
        latest.append(f"Submission gate refused {len(rejections)} recent dispatch attempt(s); last: "
                      + clip(rejections[-1].get("code"), 60) + ". Resolve the reason through the harness; "
                      "never submit through raw provider APIs.")
    permitted = []
    action = hud.get("what_should_i_do_next") or {}
    review = action.get("action_id") if isinstance(action, dict) else None
    if pending:
        permitted.append("Wait for explicit user approval of " + clip(pending.get("action"), 60)
                         + ". Only after approval run ai-harness-agent approve --session-id "
                         + clip(session.get("session_id"), 60))
    elif not frozen and review in {"CONFIRM_TASK_SPEC", "CONFIRM_DATA_RISKS"}:
        inspect = ("ai-harness validate-task" if review == "CONFIRM_TASK_SPEC"
                   else "ai-harness-agent act --action inspect_data_readiness")
        permitted.append(f"Review with {inspect}. Request user approval via "
                         f"ai-harness-agent act --action {review.lower()}. "
                         "PAUSED_FOR_APPROVAL means wait.")
    elif not frozen and review == "ESTABLISH_VERIFIED_BASELINE":
        permitted.append("Review the baseline config. Run ai-harness-agent act --action run_smoke_test "
                         "--config-path <baseline.yaml> before authorized run_full_validation.")
    elif not frozen and review == "LOCK_BASELINE_ANCHOR":
        baseline = (hud.get("what_is_current_best") or {}).get("baseline") or {}
        if baseline.get("id"):
            permitted.append("Review the verified result before ai-harness-agent act --action "
                             "establish_baseline_anchor --baseline-id " + clip(baseline["id"], 90))
    elif not frozen and not active and action:
        permitted.append("Gate-checked next: " + clip(action, 130))
    if isinstance(memory.get("verified_run_count"), int) and memory["verified_run_count"] >= 2:
        permitted.append("Compare verified runs: compare_experiments, inspect_episode, check_regressions.")
    permitted.append("Typed Bridge Actions: inspect_experiment, inspect_diagnostics, search_research_memory.")
    if packet.get("refresh_required"):
        permitted.append("Derived state needs refresh: ai-harness-agent --project-root . refresh-context")
    permitted.append("Approval requirements remain in force. Details: context --format json; RESEARCH_PROGRESS.md.")
    sections = [("Objective and state", "\n".join(objective), 700),
                ("Active Blockers", "\n".join(blockers) or "No active blockers reported.", 1200),
                ("Verified incumbent and metrics", incumbent_text, 400),
                ("Latest probe / unresolved result", "\n".join(latest) or "No unresolved result or latest probe recorded.", 800),
                ("Next permitted actions", "\n".join(permitted), 500)]
    title = "# AI-HARNESS CONTEXT PACKET\n"
    parts = [title]
    for heading, body, budget in sections:
        parts.append(f"## {heading}\n{clip(body, budget)}\n")
    rendered = "\n".join(parts)
    if len(rendered) > max_chars:
        marker = "\n... [truncated; see context --format json]\n"
        rendered = rendered[:max(0, max_chars - len(marker))] + marker[:max_chars]
    return rendered



def _truncate_text(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"



def _research_continuity_hud_lines(memory: Dict[str, Any]) -> List[str]:
    """Render the research memory payload as compact HUD lines.

    The pre-fix HUD embedded the full payload as one raw ``json.dumps`` line
    (~500 tokens even for an empty workspace, far more with real research
    history) — exactly the context saturation the framework forbids. The full
    payload stays available via ``context --format json`` and the research
    memory actions; the HUD only surfaces what a restarted agent needs to
    resume: counts, latest checkpoint conclusion/next action, recent decisions
    with lessons, unreviewed results, progress path.
    """
    lines: List[str] = []
    root = memory.get("root")
    if root:
        from harness.audit_gate import scan_dispatch_scripts
        report = scan_dispatch_scripts(root)
        for finding in report["findings"]:
            if not finding.get("acknowledged"):
                lines.append(f"- ?? UNAUTHORIZED DISPATCH SCRIPT DETECTED: {finding['path']}")
    if memory.get("macro_hypothesis_map"):
        from harness.macro_research import macro_hud_lines
        lines.extend(macro_hud_lines(memory["macro_hypothesis_map"], memory["retrospective_status"],
                                     memory.get("latest_macro_review")))
    streak = memory.get("consecutive_non_improvements") or 0
    lines.append(
        f"- Entries: {memory.get('entry_count', 0)} (insights {memory.get('insight_count', 0)}, "
        f"open {memory.get('open_insight_count', 0)}) | verified runs: {memory.get('verified_run_count', 0)} | "
        f"non-improvement streak: {streak}"
        + (" | REASSESS PLATEAU" if memory.get("reassess_recommended") else "")
    )
    verified_run_count = int(memory.get("verified_run_count", 0) or 0)
    insight_count = int(memory.get("insight_count", 0) or 0)
    machine_decision_count = int(memory.get("machine_decision_count", 0) or 0)
    ungrounded_count = int(memory.get("ungrounded_insight_count", insight_count) or 0)
    if ((verified_run_count <= 1 and insight_count > 3) or ungrounded_count > 0):
        lines.append(
            f"- ?? EPISTEMIC DISCONNECT WARNING: {verified_run_count} validated run(s), "
            f"{machine_decision_count} machine decisions. {ungrounded_count} ungrounded insights quarantined. "
            "Ground current state strictly in verified runs; do not infer models or scores from legacy notes."
        )
    checkpoint = memory.get("latest_checkpoint")
    if checkpoint:
        grounded = bool(checkpoint.get("evidence")) and bool(checkpoint.get("evidence_currently_verified"))
        if verified_run_count == 0 or not grounded:
            lines.append(
                "- [QUARANTINED NOTE] Latest checkpoint: ungrounded narrative excluded "
                "(no verified runs). Base next action strictly on verified state."
            )
        else:
            ids = ", ".join(str(i)[:8] for i in (checkpoint.get("insight_ids") or [])[:3])
            suffix = f" [{ids}]" if ids else ""
            conclusion = _truncate_text(checkpoint.get("conclusion"), 160)
            next_action = _truncate_text(checkpoint.get("next_action"), 140)
            lines.append(f"- [UNVERIFIED NOTE] Latest checkpoint: {conclusion} -> next: {next_action}{suffix}")
    rendered_decisions = 0
    for decision in reversed(memory.get("recent_decisions") or []):
        outcome = decision.get("effective_outcome", decision.get("outcome")) or "recorded"
        conclusion = _truncate_text(decision.get("conclusion"), 120)
        if decision.get("verification_status") == "machine_evaluated":
            lesson = _truncate_text(decision.get("lesson"), 120)
            lines.append(f"- Recent decision ({outcome}): {conclusion}" + (f" | lesson: {lesson}" if lesson else ""))
        else:
            lines.append(f"- Recent decision (unverified interpretation): {conclusion} [UNVERIFIED]")
        rendered_decisions += 1
        if rendered_decisions >= 2:
            break
    frontier = memory.get("research_frontier") or []
    frontier_label = (
        "empty"
        if not frontier
        else "; ".join(
            f"{str(state.get('insight_id', '?'))[:8]}={state.get('status')}"
            for state in frontier[:3]
        )
    )
    lines.append(
        f"- Unreviewed results: {memory.get('unreviewed_result_count', 0)} | frontier: {frontier_label}"
    )
    progress = memory.get("progress_path")
    if progress:
        lines.append(f"- Progress: `{progress}`")
    if memory.get("progress_warning"):
        lines.append(f"- \u26a0\ufe0f {memory['progress_warning']}")
    if memory.get("reassess_recommended") or streak >= 2:
        if memory.get("competition_task"):
            lines.append(
                "- \u26a0\ufe0f STAGNATION / PLATEAU ADVISORY: Stop repeating the stalled mechanism, not competition research. "
                "Inspect diagnostics and recent discussions, choose a distinct mechanism, preregister its insight/probe/decision rule, and continue full validation."
            )
        else:
            lines.append(
                "- \u26a0\ufe0f STAGNATION / PLATEAU ADVISORY: Honor the task-scoped recovery gate. Continue diagnostics, research notes and bounded recovery probes; do not treat the pause as a freeze."
            )
    if memory.get("submission_pause"):
        if memory.get("competition_task"):
            lines.append("- STAGNATION_PAUSE: promotion/submission of the stalled line is paused. Full validation remains open for distinct preregistered competition mechanisms; a machine-evaluated supported result can clear the pause. A new session or narrative cannot clear it.")
        else:
            lines.append("- STAGNATION_PAUSE: promotion/submission and ordinary full validation are paused for this non-competition task. Register the bounded recovery probe; diagnostics and smoke tests remain available.")
    rec_path = Path(memory.get("root", ".")) / ".ai-harness" / "reconciliation_report.json"
    if rec_path.is_file():
        try:
            rec_data = json.loads(rec_path.read_text(encoding="utf-8"))
            if rec_data.get("status") == "DISCREPANCY_DETECTED":
                unexp = rec_data.get("unexplained_submissions", [])
                ref_sample = unexp[0].get("ref") if unexp else "N/A"
                lines.append(
                    f"- 🚨 UNEXPLAINED SUBMISSIONS DETECTED: {len(unexp)} unrecorded submission(s) on provider (e.g. Ref {ref_sample}). "
                    "Custom dispatch scripts are prohibited. Run 'ai-harness-agent act --action acknowledge_external_submissions'."
                )
        except StateIntegrityError:
            raise
        except Exception:
            pass
    return lines



def _load_reconciliation_report(project_root: Path) -> Optional[Dict[str, Any]]:
    """Load the workspace's cached report; malformed reports are shown as unknown."""
    path = project_root / ".ai-harness" / "reconciliation_report.json"
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("report must be an object")
        from harness.policy_schema import validate_document

        validate_document("reconciliation_report", report)
        return report
    except StateIntegrityError:
        raise
    except Exception:
        return {"status": "UNKNOWN", "reason_code": "REPORT_UNREADABLE", "checked_at": "unknown"}



def _model_assets_hud_summary(
    project_root: Path,
    task_id: str,
    selected_exp_id: Optional[str],
    competition_rules: Dict[str, Any],
    artifacts_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read a compact model index and one selected run lock without loading weights.

    The fast path reads aggregate counts only. If the summary is absent or its
    object-directory generation is stale, it counts filenames and marks all
    models unverified; it never opens every definition or artifact manifest.
    """
    root = Path(project_root)
    models_root = root / ".ai-harness" / "models"
    object_dir = models_root / "objects"
    index_path = models_root / "index.json"
    try:
        object_mtime_ns = object_dir.stat().st_mtime_ns
    except OSError:
        object_mtime_ns = None

    index: Dict[str, Any] = {}
    try:
        if index_path.stat().st_size <= 64 * 1024:
            parsed = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("schema_version") == 1:
                index = parsed
    except (OSError, json.JSONDecodeError):
        pass

    index_current = index.get("objects_mtime_ns") == object_mtime_ns
    if index_current:
        registered = int(index.get("registered_count", 0))
        task_summary = (index.get("tasks") or {}).get(task_id, {})
        if task_summary.get("competition_rules") == (competition_rules or {}):
            eligible = int(task_summary.get("eligible_count", 0))
        else:
            eligible = 0
        unverified = int(index.get("unverified_count", registered))
    else:
        try:
            registered = sum(1 for path in object_dir.glob("*.json") if path.is_file())
        except OSError:
            registered = 0
        eligible = 0
        unverified = registered

    lock: Dict[str, Any] = {}
    receipt: Dict[str, Any] = {}
    if selected_exp_id and Path(selected_exp_id).name == selected_exp_id:
        artifact_base = Path(artifacts_root) if artifacts_root is not None else root / ".ai-harness" / "artifacts"
        run_dir = artifact_base / selected_exp_id
        for name, target in (("model_lock.json", lock), ("model_policy_receipt.json", receipt)):
            path = run_dir / name
            try:
                if path.stat().st_size <= 256 * 1024:
                    document = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(document, dict):
                        target.update(document)
            except (OSError, json.JSONDecodeError):
                pass

    roots = lock.get("roots", [])
    if not isinstance(roots, list):
        roots = []
    selected_roots = []
    for item in roots:
        if not isinstance(item, dict):
            continue
        phases = item.get("phases")
        if isinstance(phases, list) and phases and "inference" not in phases:
            continue
        selected_roots.append(item)

    parameter_values = []
    for item in selected_roots:
        definition = item.get("definition") if isinstance(item.get("definition"), dict) else {}
        facts = definition.get("parameter_facts") if isinstance(definition.get("parameter_facts"), dict) else {}
        value = facts.get("exact_param_count")
        basis = facts.get("count_basis", "logical_total")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0 and basis == "logical_total":
            parameter_values.append(value)
        else:
            parameter_values.append(None)
    parameter_count = (
        sum(value for value in parameter_values if value is not None)
        if parameter_values and all(value is not None for value in parameter_values)
        else None
    )
    limit = competition_rules.get("max_total_parameters")
    if limit is None:
        limit = competition_rules.get("max_llm_parameters")
    cutoff = competition_rules.get("model_weight_release_cutoff")
    cutoff_status = "missing"
    if cutoff and selected_roots:
        cutoff_status = "ok"
        inclusive = competition_rules.get("weight_cutoff_inclusive", True)
        try:
            cutoff_date = datetime.date.fromisoformat(str(cutoff))
        except StateIntegrityError:
            raise
        except ValueError:
            cutoff_status = "missing"
        else:
            for item in selected_roots:
                definition = item.get("definition") if isinstance(item.get("definition"), dict) else {}
                if str(definition.get("kind", "")).lower() != "pretrained":
                    continue
                release = (definition.get("release") or {}).get("public_release_date")
                if not release:
                    cutoff_status = "missing"
                    break
                try:
                    release_date = datetime.date.fromisoformat(str(release))
                except StateIntegrityError:
                    raise
                except ValueError:
                    cutoff_status = "missing"
                    break
                after_cutoff = (
                    release_date > cutoff_date
                    if inclusive
                    else release_date >= cutoff_date
                )
                if after_cutoff:
                    cutoff_status = "violation"
                    break

    def _billions(value: Any) -> str:
        if not isinstance(value, int) or isinstance(value, bool):
            return "?"
        return f"{value / 1_000_000_000:.3f}"

    lock_digest = lock.get("model_lock_digest")
    summary = (
        f"Models [{task_id}]: {registered} registered; {eligible} eligible, {unverified} unverified. "
        f"Plan: {_billions(parameter_count)}B/{_billions(limit)}B; cutoff: {cutoff_status}."
    )
    return {
        "task_id": task_id,
        "registered": registered,
        "eligible": eligible,
        "unverified": unverified,
        "selected_exp_id": selected_exp_id,
        "parameter_count": parameter_count,
        "parameter_limit": limit,
        "cutoff_status": cutoff_status,
        "model_lock_digest": lock_digest,
        "policy_status": receipt.get("status", "unknown"),
        "summary": summary,
    }



def adoption_gate_lines(
    hygiene: Optional[Dict[str, Any]], total_experiments: int = 0
) -> List[str]:
    """T3 session-start adoption gate (aexp pattern, host-agnostic layer).

    Rendered into the Context HUD AND the start-session observation so the
    bypass evidence / zero-experiment state is in front of the agent at the
    session entry point itself - not only if it happens to call `context`.
    """
    hygiene = hygiene or {}
    bypassed = [
        f for f in hygiene.get("findings", []) if f.get("kind") == "bypassed_run_output"
    ]
    total_experiments = int(total_experiments or 0)
    if not bypassed and total_experiments != 0:
        return []
    lines = ["## ⛔ Adoption protocol — read before any experiment work"]
    if bypassed:
        sample = bypassed[0].get("detail", "")
        n_dirs = max(int(f.get("dir_count") or 0) for f in bypassed)
        scope = (
            f"**{n_dirs} run-output dir(s) lack harness evidence**"
            if n_dirs
            else "**run-output dirs lack harness evidence**"
        )
        lines.append(
            f"- {scope} — dirs created OUTSIDE the harness (manual `kaggle kernels push` / "
            "ad-hoc scripts): no audit trail, no leaderboard record, invisible "
            "to the framework. " + sample[:160]
        )
    if total_experiments == 0:
        lines.append(
            "- **0 harness experiments so far.** Every experiment MUST go "
            "through `create_experiment` → `run_smoke_test` → "
            "`run_full_validation` (Bridge actions below) — there is no "
            "supported alternative path for tracked runs."
        )
    lines.append(
        "- If harness dispatch fails, **report the failure** — do not silently "
        "fall back to a manual run. Manual pushes are the human operator's "
        "privilege (`AI_HARNESS_ALLOW_MANUAL=1`), not the agent's."
    )
    lines.append(
        "- Do not delete or rename run-output dirs to make this warning "
        "disappear; surface them to the user instead."
    )
    return lines
