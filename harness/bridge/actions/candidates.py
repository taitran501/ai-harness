"""Candidate composition, external predictions, and optimization actions.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from harness.bridge_common import ActionObservation, TypedActionName


class CandidatesActionsMixin:
    def _handle_synthesize_candidate_or_promote_candidate_or_build_ensemble(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        name = params.get("name", f"{session.session_id}_router")
        mode = params.get("mode", "specialist_router")
        source_map = params.get("source_map")
        if act == TypedActionName.PROMOTE_CANDIDATE.value:
            if not params.get("exp_id"):
                raise ValueError("Promotion requires exp_id")
            mode = "single_model"
            source_map = {"source_exp": params["exp_id"]}
        if not source_map:
            raise ValueError("Explicit source_map is required")
        # Anti-duplicate-submission guard: an agent may re-synthesize the
        # same recipe under a new display name to "preserve" a submission
        # or pad the candidate pool. Reject an identical recipe unless the
        # agent explicitly justifies a revisit (the recipe is otherwise
        # byte-identical, so a new name adds no scientific signal).
        from harness.candidates import _candidate_recipe_fingerprint, _stored_recipe_fingerprint

        new_fp = _candidate_recipe_fingerprint(mode, self._candidate_source_ids(mode, source_map), source_map)
        existing_fps = {
            _stored_recipe_fingerprint(c): c["id"]
            for c in self.comp_state.state["candidate_pool"].get("synthesized_candidates", [])
            if c.get("recipe_fingerprint")
        }
        if new_fp in existing_fps and not str(params.get("revisit_reason", "")).strip():
            raise ValueError(
                f"Candidate recipe already exists as '{existing_fps[new_fp]}'. "
                f"Re-synthesizing the same sources/mode/weights under a new name does not "
                f"create a new submission. Provide 'revisit_reason' to intentionally revisit "
                f"this recipe, or choose different sources." if act != "promote_candidate" else
                f"Candidate for this experiment is already in the pool as '{existing_fps[new_fp]}'"
            )
        entry = self.comp_state.synthesize_candidate(
            name=name, mode=mode, source_map=source_map
        )
        session.compute_usage["candidate_operations"] = (
            int(session.compute_usage.get("candidate_operations", 0)) + 1
        )

        oof_abs = self.project_root / entry["oof_path"]
        synth_score, detail_scores = self._evaluate_oof_dataframe(oof_abs)
        base_score = float(
            self.comp_state.compute_candidate_pool(journal).get(
                "baseline_score"
            )
            or self.comp_state.spec.get("primary_metric_baseline")
            or 0.0
        )
        delta = round(
            (synth_score - base_score)
            * (1 if self.task_spec.direction == "maximize" else -1),
            4,
        )

        min_imp = self._get_spec_min_improvement(session)
        max_rej = int(session.budget.get("max_consecutive_rejections") or 3)
        if delta >= min_imp:
            session.consecutive_rejections = 0
        else:
            session.consecutive_rejections += 1
        session.reassess_recommended = session.consecutive_rejections >= max_rej

        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Synthesized candidate '{entry['id']}' via '{mode}' (Real OOF Composite={synth_score:.4f}, Δ={delta:+.4f}).",
            composite_score=synth_score,
            metric_delta=delta,
            fold_variance=None,
            advisory=(
                "REASSESS_RECOMMENDED" if session.reassess_recommended else None
            ),
            artifact_path=entry["oof_path"],
            data={**entry, "scores": detail_scores},
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_register_external_prediction(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.candidates import register_external_prediction

        name = params.get("name") or params.get("exp_id")
        if not name:
            raise ValueError("Action 'register_external_prediction' requires 'name' (or 'exp_id').")
        oof_file = params.get("oof_file") or params.get("oof_path")
        if not oof_file:
            raise ValueError("Action 'register_external_prediction' requires 'oof_file'.")
        test_file = params.get("test_file") or params.get("test_path")

        res = register_external_prediction(
            project=self.project,
            name=name,
            oof_path=oof_file,
            test_path=test_file,
            author=params.get("author", "grandmaster"),
            source=params.get("source", "external_import"),
            notes=params.get("notes", ""),
        )
        session.compute_usage["candidate_operations"] = (
            int(session.compute_usage.get("candidate_operations", 0)) + 1
        )
        cand_score = float(res.get("primary_score", 0.0))
        base_score = float(
            self.comp_state.compute_candidate_pool(journal).get("baseline_score")
            or self.comp_state.spec.get("primary_metric_baseline")
            or 0.0
        )
        delta = round(
            (cand_score - base_score) * (1 if self.task_spec.direction == "maximize" else -1),
            4,
        )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Registered external prediction '{name}' ({res.get('metric')}={cand_score:.4f}, Δ={delta:+.4f}, rows={res.get('rows')}).",
            composite_score=cand_score,
            metric_delta=delta,
            artifact_path=res.get("artifact_dir"),
            data=res,
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_optimize_blend(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.candidates import find_optimal_blend_weights

        components = params.get("components") or params.get("component_ids") or []
        if isinstance(components, str):
            try:
                components = json.loads(components)
            except Exception:
                components = [c.strip() for c in components.split(",") if c.strip()]
        if len(components) < 2:
            raise ValueError("Action 'optimize_blend' requires at least 2 experiment IDs in 'components'.")

        blend_mode = params.get("mode") or params.get("blend_mode")
        opt_res = find_optimal_blend_weights(
            project=self.project,
            component_ids=components,
            blend_mode=blend_mode,
            maxiter=int(params.get("maxiter", 150)),
        )

        create_cand = params.get("create_candidate", True)
        cand_entry = None
        if create_cand and opt_res.get("superiority_satisfied"):
            name = params.get("name", f"blend_{'_'.join(components[:3])}")
            cand_entry = self.comp_state.synthesize_candidate(
                name=name,
                mode=opt_res["blend_mode"],
                source_map={
                    "components": components,
                    "weights": opt_res["optimal_weights"],
                },
            )
            session.compute_usage["candidate_operations"] = (
                int(session.compute_usage.get("candidate_operations", 0)) + 1
            )

        if cand_entry:
            summary_msg = f"Optimized blend candidate '{cand_entry['id']}' ({opt_res['blend_mode']}) at {opt_res['best_score']:.4f} (Δ vs best constituent={opt_res['gain_vs_best_constituent']:+.4f})."
            art_path = cand_entry.get("oof_path")
        else:
            summary_msg = f"Blend optimization found weights {opt_res['weights_dict']}, best_score={opt_res['best_score']:.4f} (Δ vs best={opt_res['gain_vs_best_constituent']:+.4f})."
            art_path = None

        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=summary_msg,
            composite_score=opt_res["best_score"],
            metric_delta=opt_res["gain_vs_best_constituent"],
            artifact_path=art_path,
            data={"optimization": opt_res, "candidate": cand_entry},
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_optimize_threshold(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.endgame_submission import ThresholdOptimizer

        pool = self.comp_state.compute_candidate_pool(journal)
        default_exp = (
            (pool.get("overall_best") or {}).get("id")
            or self.comp_state.state["gates"].get("baseline_exp_id")
            or "baseline"
        )
        exp_id = params.get("exp_id", default_exp)
        from harness.threshold_data import load_binary_threshold_data

        y_true, y_prob, source_metadata = load_binary_threshold_data(
            self.project, self.task_spec, self.task_plugin, exp_id
        )

        metric = params.get("metric", "f1")
        num_th = int(params.get("num_thresholds", 181))
        best_th, best_score = ThresholdOptimizer.optimize_threshold(
            y_true=y_true,
            y_prob=y_prob,
            metric=metric,
            num_thresholds=num_th,
        )

        preds_05 = (y_prob >= 0.5).astype(int)
        from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
        m_lower = metric.lower()
        if m_lower in {"kappa", "cohen_kappa"}:
            base_05_score = float(cohen_kappa_score(y_true, preds_05))
        elif m_lower in {"accuracy", "acc"}:
            base_05_score = float(accuracy_score(y_true, preds_05))
        else:
            base_05_score = float(f1_score(y_true, preds_05, zero_division=0))
        delta = round(best_score - base_05_score, 4)

        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Optimized decision threshold for '{exp_id}': best_th={best_th:.3f} ({metric}={best_score:.4f}, Δ vs 0.5={delta:+.4f}).",
            composite_score=best_score,
            metric_delta=delta,
            data={
                "exp_id": exp_id,
                "metric": metric,
                "best_threshold": best_th,
                "best_score": round(best_score, 5),
                "baseline_score_at_05": round(base_05_score, 5),
                "gain": delta,
                **source_metadata,
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_generate_microdose_probe(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.endgame_submission import MicroDoseProbeGenerator

        base = params.get("base") or params.get("base_exp_id") or params.get("base_csv")
        probe = params.get("probe") or params.get("probe_exp_id") or params.get("probe_csv")
        if not base or not probe:
            raise ValueError("Action 'generate_microdose_probe' requires 'base' and 'probe'.")

        base_path = Path(base)
        if not base_path.exists():
            cand = self.artifacts_dir / base / "test_predictions.csv"
            if cand.is_file():
                base_path = cand
            else:
                raise FileNotFoundError(f"Base submission file not found: {base}")

        probe_path = Path(probe)
        if not probe_path.exists():
            cand = self.artifacts_dir / probe / "test_predictions.csv"
            if cand.is_file():
                probe_path = cand
            else:
                raise FileNotFoundError(f"Probe submission file not found: {probe}")

        alpha = float(params.get("alpha", 0.03))
        if alpha > 0.08:
            alpha = 0.08

        out_file = params.get("output_csv")
        if not out_file:
            out_file = self.project_root / "submissions" / f"probe_{base_path.parent.name}_{probe_path.parent.name}_a{int(alpha*100)}.csv"

        report = MicroDoseProbeGenerator.generate_probe(
            base_csv=base_path,
            probe_csv=probe_path,
            output_csv=out_file,
            alpha=alpha,
            space=params.get("space", "logit"),
            id_column=self.task_spec.id_column,
        )

        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Generated micro-dose probe (α={alpha:.2f}, space='{report['space']}'): Spearman r={report['spearman_correlation_vs_base']:.4f}, max_diff={report['max_absolute_diff']:.4f}.",
            artifact_path=report["output_path"],
            data=report,
            elapsed_seconds=round(time.time() - t0, 3),
        )
