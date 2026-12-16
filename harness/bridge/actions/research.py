"""Research memory, evidence checks, and candidate preflight actions.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import time

import yaml
from harness.bridge_common import ActionObservation


class ResearchActionsMixin:
    def _handle_research_memory_group(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        if act in {"compare_experiments", "inspect_episode", "check_regressions"}:
            from harness.episode_comparison import compare_experiments
            from harness.regression_checks import check_regressions
            if act == "inspect_episode" and params.get("episode_id") is None:
                raise ValueError("inspect_episode requires episode_id")
            check = check_regressions if act == "check_regressions" else compare_experiments
            result = check(self.project, self.task_spec, **params)
            return ActionObservation(call.step_index, act, "SUCCESS",
                                     f"Compared {result['matched']} verified validation IDs.",
                                     data=result, elapsed_seconds=round(time.time() - t0, 3))
        memory = self._research_memory()
        if act == "record_macro_review":
            from harness.macro_research import record_macro_review
            result = record_macro_review(memory, params, session_id=session.session_id)
        elif act == "get_macro_hypothesis_map":
            from harness.macro_research import compute_macro_hypothesis_map
            result = compute_macro_hypothesis_map(memory, memory.sync())
        elif act == "check_retrospective_status":
            from harness.macro_research import retrospective_status
            from harness.stagnation import StagnationController
            result = retrospective_status(memory, memory.sync(), StagnationController(self.project).reconcile_results())
        elif act == "candidate_preflight":
            from harness.candidate_preflight import run_candidate_preflight
            candidate_p = (
                params.get("candidate_path")
                or params.get("candidate")
                or params.get("path")
                or params.get("file")
                or params.get("pred")
                or params.get("predictions")
                or params.get("candidate_evidence_id")
            )
            if not candidate_p:
                raise ValueError("candidate_path (e.g. --candidate <path>) is required for candidate_preflight.")
            result = run_candidate_preflight(
                self.project.root,
                candidate_path=candidate_p,
                incumbent_path=params.get("incumbent_path") or params.get("incumbent") or params.get("baseline"),
                id_col=params.get("id_col"),
                pred_col=params.get("pred_col"),
                citation_dependencies=params.get("citation_dependencies"),
                source_exp_id=params.get("source_exp_id"),
            )
        elif act == "validate_candidate_pitch":
            from harness.candidate_preflight import validate_candidate_pitch
            result = validate_candidate_pitch(
                self.project.root,
                preflight_id=params.get("preflight_id"),
                candidate_path=params.get("candidate_path"),
                claim_kind=params.get("claim_kind", "submission_candidate"),
                candidate_exp_id=params.get("candidate_exp_id"),
                incumbent_exp_id=params.get("incumbent_exp_id"),
                paired_oof_evaluation_id=params.get("paired_oof_evaluation_id"),
                citation_dependencies=params.get("citation_dependencies"),
            )
        elif act == "reconcile_submissions":
            from harness.reconciliation import reconcile_provider_submissions
            comp = params.get("competition") or (self.spec.get("competition", {}).get("id") if hasattr(self, "spec") and isinstance(self.spec, dict) else None) or "competition"
            result = reconcile_provider_submissions(self.project.root, competition=comp)
        elif act == "acknowledge_external_submissions":
            from harness.reconciliation import acknowledge_external_submissions
            result = acknowledge_external_submissions(
                self.project.root,
                refs=params.get("refs") or params.get("unexplained_refs") or [],
                reason=params.get("reason", "Operator acknowledged external run"),
                operator=params.get("operator"),
            )
        elif act == "register_recovery_probe":
            from harness.stagnation import StagnationController
            result = StagnationController(self.project).register_recovery_probe(**params)
        elif act == "search_research_memory":
            result = {"matches": memory.search(params.get("query", ""), params.get("limit", 8))}
        elif act == "record_research_insight":
            # Defensive extraction with rich aliases
            title = (
                params.get("title")
                or params.get("name")
                or params.get("insight")
                or params.get("summary")
            )
            observation = (
                params.get("observation")
                or params.get("hypothesis")
                or params.get("description")
                or params.get("content")
                or params.get("details")
                or params.get("text")
                or ""
            )
            if not title:
                title = (str(observation).split(".")[0][:80] if observation else "Untitled Insight")
            mechanism = (
                params.get("mechanism")
                or params.get("rationale")
                or params.get("reason")
                or params.get("hypothesis")
                or "Empirical mechanism"
            )
            next_action = (
                params.get("next_action")
                or params.get("action")
                or params.get("plan")
                or params.get("next_steps")
                or params.get("todo")
                or "Execute probe"
            )
            evidence = params.get("evidence")
            if isinstance(evidence, str) and " " in evidence and not any(e in evidence for e in [r["exp_id"] for r in memory.sync()]):
                observation = f"{observation} [Evidence reference: {evidence}]".strip()
                evidence = None
            result = memory.record_insight(
                title=title,
                observation=observation,
                mechanism=mechanism,
                mechanism_id=params.get("mechanism_id"),
                next_action=next_action,
                evidence=evidence,
                parent_insight_id=params.get("parent_insight_id"),
                family_id=params.get("family_id", "unclassified"), source_refs=params.get("source_refs"),
                citation_claims=params.get("citation_claims"),
                citation_audit_refs=params.get("citation_audit_refs"),
                empirical_status=params.get("empirical_status", "hypothesis"),
                decision_evaluation_id=params.get("decision_evaluation_id"),
                session_id=session.session_id,
            )
        elif act == "plan_research_probe":
            # Defensive extraction with aliases and sensible defaults
            control = (
                params.get("control")
                or params.get("baseline")
                or params.get("reference")
                or params.get("comparator")
                or "exp000_baseline"
            )
            intervention = (
                params.get("intervention")
                or params.get("treatment")
                or params.get("candidate")
                or params.get("experiment")
                or params.get("action")
                or params.get("description")
                or "Intervention probe"
            )
            expected_observation = (
                params.get("expected_observation")
                or params.get("expected_result")
                or params.get("expected")
                or params.get("expectation")
                or "Primary metric improves relative to control baseline"
            )
            alternative_explanation = (
                params.get("alternative_explanation")
                or params.get("alternative")
                or params.get("alternative_hypothesis")
                or params.get("fallback_explanation")
                or "Outcome may stem from sample variance or noise rather than mechanism"
            )
            decision_rule = (
                params.get("decision_rule")
                or params.get("rule")
                or params.get("criteria")
                or params.get("decision")
                or params.get("evaluation_rule")
                or "Proceed if metric improves"
            )
            budget = (
                params.get("budget")
                or params.get("max_budget")
                or params.get("probe_budget")
                or params.get("cost")
                or "1 run"
            )
            stop_rule = (
                params.get("stop_rule")
                or params.get("stop_criteria")
                or params.get("stopping_rule")
                or params.get("termination_rule")
                or "Stop upon regression or budget limit"
            )
            insight_id = (
                params.get("insight_id")
                or params.get("insight")
                or params.get("id")
                or params.get("parent_insight_id")
            )
            if not insight_id:
                # Find most recent insight from current research memory
                recent_insights = [e for e in memory.entries() if e.get("kind") == "insight"]
                if recent_insights:
                    insight_id = recent_insights[-1]["id"]
                else:
                    raise ValueError("plan_research_probe requires 'insight_id' linking to an existing insight")
            result = memory.plan_probe(
                insight_id=insight_id,
                control=control,
                intervention=intervention,
                intervention_paths=params.get("intervention_paths"),
                confounder_review=params.get("confounder_review"),
                ablation_plan=params.get("ablation_plan"),
                expected_observation=expected_observation,
                alternative_explanation=alternative_explanation,
                decision_rule=decision_rule,
                budget=budget,
                stop_rule=stop_rule,
                session_id=session.session_id,
            )
        elif act == "trace_research_insight":
            insight_id = params.get("insight_id") or params.get("insight") or params.get("id")
            result = memory.trace(insight_id, params.get("offset", 0), params.get("limit", 20))
        elif act == "review_hypothesis":
            cfg = params.get("config")
            if cfg is None:
                path = (self.project_root / params["config_path"]).resolve()
                path.relative_to(self.project_root)
                cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            result = memory.review(cfg, params.get("revisit_reason", ""))
        elif act == "record_research_decision":
            # Defensive extraction with rich aliases
            from harness.research_memory import normalize_decision_outcome
            outcome = normalize_decision_outcome(
                params.get("outcome")
                or params.get("decision")
                or params.get("status")
                or params.get("result")
                or ""
            )
            conclusion = (
                params.get("conclusion")
                or params.get("lesson")
                or params.get("summary")
                or params.get("note")
                or params.get("finding")
                or params.get("description")
                or ""
            )
            lesson = (
                params.get("lesson")
                or params.get("conclusion")
                or params.get("summary")
                or ""
            )
            next_action = (
                params.get("next_action")
                or params.get("action")
                or params.get("plan")
                or params.get("todo")
                or params.get("next_steps")
                or ""
            )
            evidence = params.get("evidence")
            if isinstance(evidence, str) and " " in evidence and not any(e in evidence for e in [r["exp_id"] for r in memory.sync()]):
                extra_note = f"[Evidence reference: {evidence}]"
                conclusion = f"{conclusion} {extra_note}".strip()
                evidence = None
            result = memory.record_decision(
                outcome=outcome or None,
                conclusion=conclusion,
                evidence=evidence,
                next_action=next_action,
                insight_id=params.get("insight_id"),
                lesson=lesson,
                revisit_when=params.get("revisit_when") or "",
                session_id=session.session_id,
                rule_id=params.get("rule_id"),
                candidate_evidence=params.get("candidate_evidence") or (
                    {"id": params["candidate_evidence_id"], "kind": params.get("evidence_kind", "full_run"),
                     "partition": params.get("evidence_partition", "oof")} if params.get("candidate_evidence_id") else None),
                claimed_outcome=params.get("claimed_outcome"),
            )
        else:
            if not str(params.get("summary") or "").strip() or not str(params.get("next_action") or "").strip():
                raise ValueError(
                    "record_research_checkpoint requires 'summary' and 'next_action' "
                    "text fields (the checkpoint field is 'summary', not 'conclusion')"
                )
            result = memory.checkpoint(
                summary=params["summary"],
                next_action=params["next_action"],
                open_questions=params.get("open_questions", []),
                session_id=session.session_id,
                insight_ids=params.get("insight_ids"),
            )
        summary = "Research memory action completed"
        if act == "reconcile_submissions":
            status = result.get("status", "UNKNOWN")
            reason = result.get("reason_code")
            summary = f"Provider reconciliation: {status}"
            if reason:
                summary += f" ({reason})"
        elif act == "validate_candidate_pitch":
            summary = "Candidate pitch allowed" if result.get("allowed") else "Candidate pitch blocked"
            details = [*result.get("warnings", []), *result.get("errors", [])]
            if details:
                summary += ": " + " ".join(details)
        status = "FAILED" if act == "validate_candidate_pitch" and not result.get("allowed") else "SUCCESS"
        return ActionObservation(call.step_index, act, status, summary,
                                 data=result, elapsed_seconds=round(time.time() - t0, 3))

    def _handle_suggest_next_interventions(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        suggestions = self._suggest_next_interventions(limit=params.get("limit", 5))
        n = len(suggestions.get("suggestions", []))
        if suggestions["stagnation"].get("reassess_recommended"):
            summary = (f"Stagnation detected ({suggestions['stagnation']['consecutive_non_improvements']} "
                       f"consecutive non-improvements). {n} possible intervention(s).")
        else:
            summary = f"{n} possible intervention(s) to investigate."
        if suggestions.get("review_count"):
            summary += f" {suggestions['review_count']} item(s) need review."
        return ActionObservation(call.step_index, act, "SUCCESS", summary,
                                 data=suggestions, elapsed_seconds=round(time.time() - t0, 3))
