"""Experiment configuration, baseline, inspection, and execution actions.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from typing import Any, Dict

import yaml

from harness.bridge.params import parse_boolean
from harness.bridge_common import ActionObservation
from harness.grounding_gate import GroundingGate


class ExperimentsActionsMixin:
    def _handle_establish_baseline_anchor(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        gates = self.comp_state.state.get("gates", {})
        if not gates.get("spec_confirmed") or not gates.get(
            "data_risks_confirmed"
        ):
            raise ValueError(
                "Review the task contract and confirm data risks before establishing the baseline."
            )
        pool = self.comp_state.compute_candidate_pool(journal)
        default_base_id = (
            self.comp_state.state["gates"].get("baseline_exp_id")
            or self.comp_state.spec.get("baseline_anchor", {}).get(
                "default_exp_id"
            )
            or "baseline"
        )
        base_id = params.get("baseline_id") or pool.get(
            "baseline_id", default_base_id
        )
        from harness.baseline import validate_baseline_artifact

        baseline = validate_baseline_artifact(
            self.artifacts_dir,
            str(base_id),
            str(self.comp_state.spec.get("primary_metric") or "score"),
            task_spec=self.task_spec,
            plugin=self.task_plugin,
        )
        base_score = float(baseline["score"])
        self.comp_state.state["gates"]["baseline_locked"] = True
        self.comp_state.state["gates"]["baseline_exp_id"] = base_id
        self.comp_state.state["gates"]["baseline_evidence"] = baseline
        self.comp_state.save()
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Locked official baseline anchor '{base_id}' at {base_score:.4f}.",
            composite_score=base_score,
            metric_delta=0.0,
            fold_variance=None,
            artifact_path=str(
                Path(baseline["metrics_path"]).relative_to(self.project_root)
            ).replace("\\", "/"),
            data={
                "baseline_id": base_id,
                "baseline_score": base_score,
                "evidence": baseline,
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_inspect_experiment(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        pool = self.comp_state.compute_candidate_pool(journal)
        default_exp_id = (
            (pool.get("overall_best") or {}).get("id")
            or self.comp_state.state["gates"].get("baseline_exp_id")
            or "baseline"
        )
        exp_id = params.get("exp_id", default_exp_id)
        cand = next(
            (c for c in pool["all_candidates"] if c["id"] == exp_id), None
        )
        if cand is None and "exp_id" in params:
            return ActionObservation(
                step_index=call.step_index,
                action=act,
                status="FAILED",
                summary=f"Experiment '{exp_id}' not found in candidate pool.",
                data={"requested_id": exp_id},
                elapsed_seconds=round(time.time() - t0, 3),
            )
        if cand is None:
            cand = pool.get("overall_best") or {}
        raw_score = cand.get("composite_score")
        if raw_score is None:
            raw_score = cand.get("score")
        if raw_score is None:
            raw_score = self.comp_state.spec.get("primary_metric_baseline")
        cand_score = float(raw_score) if raw_score is not None else None
        score_label = f"{cand_score:.4f}" if cand_score is not None else "unavailable"
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Inspected '{cand.get('id', exp_id)}': score={score_label}, std={cand.get('fold_std')}.",
            composite_score=cand_score,
            metric_delta=cand.get("delta_vs_baseline"),
            fold_variance=cand.get("fold_std"),
            data=cand,
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_inspect_diagnostics(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        pool = self.comp_state.compute_candidate_pool(journal)
        default_exp_id = (
            (pool.get("overall_best") or {}).get("id")
            or self.comp_state.state["gates"].get("baseline_exp_id")
            or "baseline"
        )
        exp_id = params.get("exp_id", default_exp_id)
        diag_file = self.artifacts_dir / exp_id / "DIAGNOSTICS.md"
        node = journal.nodes.get(exp_id)
        bottlenecks = []
        if node and node.verified and isinstance(node.diagnostics_summary, dict):
            bottlenecks = node.diagnostics_summary.get(
                "critical_bottlenecks", []
            )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Found {len(bottlenecks)} verified diagnostic bottlenecks from '{exp_id}'; missing diagnostics are not evidence of no errors.",
            diagnostics_bottlenecks=bottlenecks,
            artifact_path=(
                str(diag_file.relative_to(self.project_root)).replace("\\", "/")
                if diag_file.exists()
                else None
            ),
            data={"exp_id": exp_id, "bottlenecks": bottlenecks},
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_create_experiment(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        pool = self.comp_state.compute_candidate_pool(journal)
        branch = params.get("branch", "feat")
        descriptor = params.get("descriptor", "iteration")
        default_parent = (
            (pool.get("overall_best") or {}).get("id")
            or self.comp_state.state["gates"].get("baseline_exp_id")
            or "baseline"
        )
        parent_id = params.get("parent_id", default_parent)
        configs_dir = self.project_root / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)

        exp_id = params.get("exp_id")
        auto_exp_note = ""
        if not exp_id:
            next_num = self.get_next_experiment_num()
            exp_id = f"exp{next_num:03d}_{branch}_{descriptor}"
        else:
            # A requested ID must never overwrite immutable artifacts. Instead of
            # failing, auto-assign the next free ID and report it in the result.
            collision_dir = None
            for hidden in [".ai-harness"]:
                art_root = self.project_root / hidden / "artifacts"
                if not art_root.exists():
                    continue
                collision_dir = next(
                    (
                        cand_dir
                        for cand_dir in art_root.iterdir()
                        if cand_dir.is_dir() and (cand_dir / exp_id).exists()
                    ),
                    None,
                )
                if collision_dir is not None:
                    break
            if collision_dir is not None:
                requested_exp_id = exp_id
                next_num = self.get_next_experiment_num()
                exp_id = f"exp{next_num:03d}_{branch}_{descriptor}"
                auto_exp_note = (
                    f"Requested ID '{requested_exp_id}' already has immutable artifacts "
                    f"at '{collision_dir / requested_exp_id}' (completed runs are "
                    f"immutable under the Correctness Contract); auto-assigned "
                    f"'{exp_id}' instead. "
                )

        cfg_path = configs_dir / f"{exp_id}.yaml"
        uncertainty = str(params.get("uncertainty_level", "low")).lower()
        task_name = self.comp_state.spec.get("name", "Competition Task")
        primary_metric = self.comp_state.spec.get("primary_metric", "score")
        parent_node = (
            journal.get_node(parent_id)
            if hasattr(journal, "get_node")
            else journal.nodes.get(parent_id)
        )
        parent_score = (
            parent_node.get_score()
            if parent_node
            else float(
                self.comp_state.spec.get("primary_metric_baseline") or 0.0
            )
        )

        modality = (
            getattr(self.task_spec, "modality", None)
            or self.comp_state.spec.get("modality", "")
        ).lower()
        task_type = (
            getattr(self.task_spec, "task_type", None)
            or self.comp_state.spec.get("task_type", "")
        ).lower()
        is_reg = (
            task_type in ("regression", "ranking")
            or "regression" in task_type
        )

        if "input_variants" in params:
            input_variants = params["input_variants"]
        elif (
            hasattr(self, "task_spec")
            and self.task_spec
            and getattr(self.task_spec, "inputs_dict", None)
            and self.task_spec.inputs_dict
        ):
            input_variants = list(self.task_spec.inputs_dict.keys())
        else:
            input_variants = ["default"]

        # Resolve model configuration dynamically from params or task_spec
        spec_model_cfg = None
        if hasattr(self, "task_spec") and self.task_spec:
            spec_meta = getattr(self.task_spec, "metadata", {}) or {}
            spec_model_cfg = (
                spec_meta.get("model")
                or spec_meta.get("default_model")
                or spec_meta.get("baseline_model")
            )
        if not spec_model_cfg and hasattr(self, "comp_state") and self.comp_state:
            spec_model_cfg = (
                self.comp_state.spec.get("model")
                or self.comp_state.spec.get("default_model")
                or self.comp_state.spec.get("baseline_model")
            )

        spec_name = None
        if isinstance(spec_model_cfg, dict):
            spec_name = spec_model_cfg.get("name")
        elif isinstance(spec_model_cfg, str):
            spec_name = spec_model_cfg

        params_model_cfg = params.get("model")
        if isinstance(params_model_cfg, dict):
            model_payload = dict(params_model_cfg)
            if "model_params" in params and isinstance(params["model_params"], dict):
                model_payload.setdefault("params", {}).update(params["model_params"])
        elif isinstance(params_model_cfg, str):
            model_payload = {
                "name": params_model_cfg,
                "params": dict(params.get("model_params", {})),
            }
        elif "model_name" in params:
            model_payload = {
                "name": params["model_name"],
                "params": dict(params.get("model_params", {})),
            }
        elif spec_model_cfg:
            if isinstance(spec_model_cfg, dict):
                model_payload = dict(spec_model_cfg)
            else:
                model_payload = {"name": spec_model_cfg, "params": {}}
            if "model_params" in params and isinstance(params["model_params"], dict):
                model_payload.setdefault("params", {}).update(params["model_params"])
        elif modality == "tabular":
            model_payload = {
                "name": "lightgbm",
                "params": {
                    "n_estimators": 100,
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                },
            }
            if "model_params" in params and isinstance(params["model_params"], dict):
                model_payload["params"].update(params["model_params"])
        elif modality in {"text", "nlp"}:
            if is_reg:
                model_payload = {
                    "name": "tfidf_ridge",
                    "params": {"alpha": 1.0},
                }
            else:
                model_payload = {
                    "name": "tfidf_logistic_regression",
                    "params": {
                        "C": 1.5,
                    },
                }
            if "model_params" in params and isinstance(params["model_params"], dict):
                model_payload["params"].update(params["model_params"])
        elif modality == "vision":
            model_payload = {
                "name": "vision",
                "params": {
                    "backbone": "convnext_tiny",
                    "epochs": 5,
                    "batch_size": 32,
                },
            }
            if "model_params" in params and isinstance(params["model_params"], dict):
                model_payload["params"].update(params["model_params"])
        else:
            model_payload = {
                "name": "baseline",
                "params": {},
            }
            if "model_params" in params and isinstance(params["model_params"], dict):
                model_payload["params"].update(params["model_params"])

        if "name" not in model_payload and "factory" not in model_payload:
            model_payload["name"] = spec_name or ("lightgbm" if modality == "tabular" else "baseline")
        if "params" not in model_payload:
            model_payload["params"] = {}

        # Strict GroundingGate-compliant YAML structure (task-agnostic defaults)
        cfg_payload: Dict[str, Any] = {
            "experiment": {
                "id": exp_id,
                "parent_id": parent_id,
                "branch": branch,
                "problem_addressed": params.get(
                    "problem_addressed",
                    f"Test a declared intervention on '{task_name}' ({primary_metric}); inspect verified parent diagnostics before implementation.",
                ),
                "hypothesis": params.get(
                    "hypothesis",
                    f"Targeted '{branch}' intervention ({descriptor}) improves '{primary_metric}' over parent '{parent_id}' by >= {self._get_spec_min_improvement(session):.4f}.",
                ),
                "intervention": params.get(
                    "intervention",
                    f"Apply '{descriptor}' configuration under branch '{branch}' while keeping CV split alignment fixed.",
                ),
                "description": f"Created via AgentBridge session {session.session_id}",
            },
            "grounding": {
                "source_type": params.get("source_type", "empirical_journal"),
                "source_id": params.get(
                    "source_id", "research_memory:unverified_proposal"
                ),
                "retrieval_summary": params.get(
                    "retrieval_summary",
                    f"Declared proposal targeting {primary_metric} on {task_name}; mechanism and source require scientist review.",
                ),
                # Anti-hallucination: do NOT fabricate a 'verified' channel.
                # If the agent did not supply a real verified_via, mark the
                # source as NOT verified so the GroundingGate / execution gate
                # can refuse to trust an ungrounded proposal. A fabricated
                # 'local_registry' here is exactly the bypass the gate exists
                # to stop (see GroundingGate.VERIFIED_VIA comment).
                "verified_via": params.get("verified_via", "not_verified"),
            },
            "assumption_register": {
                "known_facts": params.get(
                    "known_facts",
                    [
                        (f"Verified parent '{parent_id}' achieved {primary_metric}={parent_score:.4f}."
                         if parent_node and parent_node.verified else
                         f"Task contract declares primary metric '{primary_metric}'; parent performance is not verified."),
                    ],
                ),
                "assumptions": params.get(
                    "assumptions",
                    [
                        f"Intervention '{descriptor}' addresses primary error slices without increasing fold variance.",
                    ],
                ),
                "uncertainty_level": uncertainty,
                "verification_probe": params.get(
                    "verification_probe",
                    f"Run single-fold smoke test: ai-harness-run --project-root . --task-config {self.project.task_config_path.relative_to(self.project_root)} --config configs/{exp_id}.yaml --debug --fold 0",
                ),
            },
            "data": {
                "folds": params.get(
                    "folds",
                    list(range(self.task_spec.validation.get("num_folds")))
                    if isinstance(getattr(self.task_spec, "validation", None), dict)
                    and isinstance(self.task_spec.validation.get("num_folds"), int)
                    and self.task_spec.validation.get("num_folds") > 0
                    else list(range(getattr(self.task_spec.validation, "num_folds")))
                    if hasattr(getattr(self.task_spec, "validation", None), "num_folds")
                    and isinstance(getattr(self.task_spec.validation, "num_folds"), int)
                    and getattr(self.task_spec.validation, "num_folds") > 0
                    else [0, 1, 2, 3, 4]
                ),
                "input_variants": input_variants,
                "selection_variant": params.get("selection_variant", input_variants[0]),
            },
            "model": model_payload,
        }

        # Pre-verify with GroundingGate. B1-a: do NOT raise here so the
        # config is still written (keeping the create_experiment workflow
        # intact); instead we surface the grounding state in the
        # observation. The real circuit breaker is harness.runner.run(),
        # which still calls GroundingGate.verify_config(raise_on_error=True)
        # at the start of _execute_run() and refuses to train on an
        # unverified non-baseline proposal. This way an agent cannot create
        # a config with a fabricated 'verified_via' AND run it.
        grounding_ok, grounding_errors, grounding_receipt = GroundingGate.verify_config(
            cfg_payload, config_path=cfg_path, raise_on_error=False
        )
        from harness.io_utils import atomic_write_text
        from harness.state_store import workspace_lock

        if params.get("insight_id"):
            cfg_payload.setdefault("research", {})["insight_id"] = params["insight_id"]
        cfg_path.resolve().relative_to(configs_dir.resolve())
        if cfg_path.exists() or (self.artifacts_dir / exp_id / "artifact_manifest.json").exists():
            raise ValueError("Experiment ID already exists; choose a new ID")
        with workspace_lock(self.artifacts_dir):
            if cfg_path.exists():
                raise ValueError("Experiment ID already exists; choose a new ID")
            review = self._review_research_config(cfg_payload, params)
            if review["revisit_reason"]:
                cfg_payload.setdefault("research", {})["revisit_reason"] = review["revisit_reason"]
            atomic_write_text(cfg_path, yaml.safe_dump(cfg_payload, sort_keys=False, allow_unicode=True))
            self._research_memory().propose(cfg_payload, review["revisit_reason"], session.session_id)
        rel_cfg = str(cfg_path.relative_to(self.project_root)).replace(
            "\\", "/"
        )

        if grounding_ok:
            grounding_status = "PASSED"
            grounding_verification = "declared_source"
            grounding_summary = (
                f"Created config '{rel_cfg}' with declared grounding (Parent: {parent_id})."
            )
        else:
            grounding_status = "UNVERIFIED"
            grounding_verification = "unverified_placeholder"
            grounding_summary = (
                f"Created config '{rel_cfg}' (Parent: {parent_id}) but the grounding source is "
                f"NOT verified. The runner will REFUSE to train this until you supply a real "
                f"'grounding.source_id' + 'grounding.verified_via' (verify the source first). "
                f"Grounding issues: {grounding_errors}"
            )
            next_required_step = (
                f"Grounding required before run_smoke_test / run_full_validation (the runner "
                f"circuit-breaks on 'not_verified'). Verify a real source with your host "
                f"tools, then update the 'grounding' block in {rel_cfg} with source_id + "
                f"verified_via in one of: search_web | read_url_content | huggingface_hub | "
                f"mcp_gemini-docs | local_registry | verified_baseline. If the parent "
                f"baseline was verified locally, cite it (verified_via: verified_baseline). "
                f"Check with: python harness/grounding_gate.py --config {rel_cfg}"
            )

        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=(auto_exp_note + grounding_summary).strip(),
            artifact_path=rel_cfg,
            data={
                "exp_id": exp_id,
                "config_path": rel_cfg,
                "auto_assigned_exp_id": exp_id if auto_exp_note else None,
                "grounding_status": grounding_status,
                "grounding_verification": grounding_verification,
                "grounding_errors": grounding_errors,
                "next_required_step": next_required_step
                if grounding_status == "UNVERIFIED"
                else None,
                "novelty_review": review,
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_run_smoke_test(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        cfg_path = params.get("config_path")
        if not cfg_path:
            available = sorted(
                list((self.project_root / "configs").glob("exp*.yaml"))
            )
            cfg_path = (
                str(available[0].relative_to(self.project_root)).replace(
                    "\\", "/"
                )
                if available
                else "configs/baseline.yaml"
            )
        # Defense-in-depth (same as run_full_validation): reject config paths
        # that resolve outside the project root.
        cfg_path = str(self._validate_config_path(cfg_path))
        fold = str(params.get("fold", 0))
        cmd = [
            sys.executable,
            "-m",
            "harness.runner",
            "--project-root",
            str(self.project_root),
            "--task-config",
            str(self.project.task_config_path),
            "--config",
            cfg_path,
            "--debug",
            "--fold",
            fold,
            "--skip-leaderboard",
        ]
        passed, retcode, out_text, elapsed = self._run_subprocess_safe(
            cmd, timeout=min(180.0, float(params.get("_deadline_seconds", 180)))
        )
        # Only count successful smoke runs toward the budget: a FAILED smoke
        # test is a diagnostic signal, and counting it inflated smoke_runs
        # while also consuming the budget meant to bound real probe cycles.
        if passed:
            session.compute_usage["smoke_runs"] = (
                int(session.compute_usage.get("smoke_runs", 0)) + 1
            )
        failure_info = None
        if not passed:
            from harness.failure_classifier import classify_failure

            failure_info = classify_failure(out_text, returncode=retcode)
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS" if passed else "FAILED",
            summary=f"Smoke test on Fold {fold} ({cfg_path}): {'PASSED' if passed else 'FAILED'}.",
            artifact_path=cfg_path,
            data={"returncode": retcode, "tail": out_text[-500:]},
            elapsed_seconds=elapsed,
            failure=failure_info,
        )

    def _handle_run_probe(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        cfg_path = params.get("config_path")
        if not cfg_path:
            available = sorted(
                list((self.project_root / "configs").glob("exp*.yaml"))
            )
            cfg_path = (
                str(available[0].relative_to(self.project_root)).replace(
                    "\\", "/"
                )
                if available
                else "configs/baseline.yaml"
            )
        # Defense-in-depth (same as run_full_validation): reject config paths
        # that resolve outside the project root.
        cfg_path = str(self._validate_config_path(cfg_path))
        probe_samples = str(params.get("probe_samples", 100))
        fold = str(params.get("fold", 0))
        cmd = [
            sys.executable,
            "-m",
            "harness.runner",
            "--project-root",
            str(self.project_root),
            "--task-config",
            str(self.project.task_config_path),
            "--config",
            cfg_path,
            "--debug",
            "--fold",
            fold,
            "--probe-samples",
            probe_samples,
            "--skip-leaderboard",
        ]
        passed, retcode, out_text, elapsed = self._run_subprocess_safe(
            cmd, timeout=min(120.0, float(params.get("_deadline_seconds", 120)))
        )
        session.compute_usage["smoke_runs"] = (
            int(session.compute_usage.get("smoke_runs", 0)) + 1
        )
        failure_info = None
        if not passed:
            from harness.failure_classifier import classify_failure

            failure_info = classify_failure(out_text, returncode=retcode)
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS" if passed else "FAILED",
            summary=f"Fast Probe run ({probe_samples} samples, Fold {fold}, {cfg_path}): {'PASSED' if passed else 'FAILED'}.",
            artifact_path=cfg_path,
            data={"returncode": retcode, "tail": out_text[-500:]},
            elapsed_seconds=elapsed,
            failure=failure_info,
        )

    def _handle_run_full_validation(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        cfg_path = params.get("config_path")
        if not cfg_path:
            raise ValueError(
                "Parameter 'config_path' is required for 'run_full_validation'."
            )
        self._validate_config_path(cfg_path)

        backend = str(params.get("backend", "local")).lower()
        force = parse_boolean(params.get("force", False))

        full_cfg_file = self.project_root / cfg_path
        raw_cfg = (
            yaml.safe_load(full_cfg_file.read_text(encoding="utf-8"))
            if full_cfg_file.exists()
            else {}
        )
        exp_id = raw_cfg.get("experiment", {}).get("id", Path(cfg_path).stem)
        review = self._review_research_config(raw_cfg, params, for_execution=True)
        # Advisory (never blocks): same model family as earlier work.
        mechanism_warnings = [
            f"{m.get('exp_id')} ({m.get('outcome') or m.get('evidence_status')}: "
            f"{m.get('score') if m.get('score') is not None else 'n/a'})"
            for m in (review.get("mechanism_matches") or [])
        ]

        if backend in ("modal", "kaggle", "colab"):
            from harness.cloud_job_runner import CloudJobManager

            manager = CloudJobManager(self.project_root)
            job = manager.start_job(
                backend=backend,
                config_path=cfg_path,
                gpu=str(params.get("gpu") or ("L4" if backend == "colab" else "A10")),
                auto_audit=parse_boolean(params.get("auto_audit", True)),
                auto_sync=True,
                baseline_csv=params.get("baseline_csv"),
                detach=parse_boolean(params.get("detach", False)),
            )
            session.compute_usage["experiments_used"] = (
                int(session.compute_usage.get("experiments_used", 0)) + 1
            )
            session.compute_usage["cloud_runs"] = (
                int(session.compute_usage.get("cloud_runs", 0)) + 1
            )
            if exp_id not in session.experiments_run:
                session.experiments_run.append(exp_id)
            return ActionObservation(
                step_index=call.step_index,
                action=act,
                status="SUCCESS",
                summary=f"Dispatched {backend} job `{job.job_id}` for experiment `{exp_id}`; result import waits for a terminal provider state.",
                artifact_path=job.artifact_dir,
                data={
                    "job_id": job.job_id,
                    "backend": backend,
                    "status": job.status,
                    "provider_status": job.provider_status,
                    "exp_id": exp_id,
                },
                elapsed_seconds=round(time.time() - t0, 3),
            )

        if backend != "local":
            raise ValueError(f"Unsupported execution backend: {backend}")
        cmd = [
            sys.executable,
            "-m",
            "harness.runner",
            "--project-root",
            str(self.project_root),
            "--task-config",
            str(self.project.task_config_path),
            "--config",
            cfg_path,
            "--backend",
            "local",
        ]
        if force:
            cmd.append("--force")

        passed, retcode, out_text, elapsed = self._run_subprocess_safe(
            cmd,
            timeout=min(1800.0, float(params.get("_deadline_seconds", 1800))),
        )

        # Update compute usage
        session.compute_usage["experiments_used"] = (
            int(session.compute_usage.get("experiments_used", 0)) + 1
        )
        session.compute_usage["local_runs"] = (
            int(session.compute_usage.get("local_runs", 0)) + 1
        )

        if exp_id not in session.experiments_run:
            session.experiments_run.append(exp_id)

        max_rej = int(session.budget.get("max_consecutive_rejections") or 3)
        if not passed:
            session.consecutive_rejections += 1
            session.reassess_recommended = (
                session.consecutive_rejections >= max_rej
            )
            from harness.failure_classifier import classify_failure
            return ActionObservation(
                step_index=call.step_index,
                action=act,
                status="FAILED",
                summary=f"Full validation ({backend}) failed for '{exp_id}'.",
                advisory=(
                    "REASSESS_RECOMMENDED"
                    if session.reassess_recommended
                    else None
                ),
                artifact_path=str(
                    (self.artifacts_dir / exp_id).relative_to(self.project_root)
                ).replace("\\", "/"),
                data={
                    "returncode": retcode,
                    "tail": out_text[-600:],
                    **({"mechanism_warnings": mechanism_warnings} if mechanism_warnings else {}),
                },
                elapsed_seconds=elapsed,
                failure=classify_failure(out_text, returncode=retcode),
            )

        # Reload TreeJournal and evaluate metrics
        journal.sync_from_artifacts(self.artifacts_dir)
        pool = self.comp_state.compute_candidate_pool(journal)
        base_score = float(
            pool.get("baseline_score")
            or self.comp_state.spec.get("primary_metric_baseline")
            or 0.0
        )
        oof_path = self.artifacts_dir / exp_id / "oof_predictions.csv"

        if oof_path.exists():
            comp_score, detail_scores = self._evaluate_oof_dataframe(oof_path)
        else:
            node = journal.get_node(exp_id)
            comp_score = node.get_score() if node else 0.0
            detail_scores = {"composite_score": comp_score}

        delta = round(
            (comp_score - base_score)
            * (1 if self.task_spec.direction == "maximize" else -1),
            4,
        )
        min_imp = self._get_spec_min_improvement(session)
        verified_runs = self._research_memory().sync()
        current = next((r for r in verified_runs if r["exp_id"] == exp_id), None)
        comparable = [r["utility"] for r in verified_runs if current and
                      r["exp_id"] != exp_id and r["comparison_group"] == current["comparison_group"]]
        incumbent_gain = current["utility"] - max(comparable) if current and comparable else None
        if incumbent_gain is None or (incumbent_gain > 0 and incumbent_gain >= min_imp):
            session.consecutive_rejections = 0
        else:
            session.consecutive_rejections += 1
        session.reassess_recommended = session.consecutive_rejections >= max_rej

        diag_json = self.artifacts_dir / exp_id / "diagnostics.json"
        bottlenecks = []
        if diag_json.exists():
            try:
                bottlenecks = json.loads(
                    diag_json.read_text(encoding="utf-8")
                ).get("critical_bottlenecks", [])
            except Exception:
                pass

        validation_cfg = self.comp_state.spec.get("validation") or {}
        data_cfg = (
            self.comp_state.spec.get("data_config")
            or self.comp_state.spec.get("data")
            or {}
        )
        validation_strategy = (
            validation_cfg.get("strategy")
            or validation_cfg.get("scheme")
            or data_cfg.get("split_strategy")
            or "configured validation"
        )
        fold_count = (
            validation_cfg.get("n_folds")
            or validation_cfg.get("num_folds")
            or data_cfg.get("n_folds")
        )
        validation_label = (
            f"{validation_strategy} ({fold_count} folds)"
            if fold_count
            else str(validation_strategy)
        )

        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Completed {validation_label} ({backend}) for '{exp_id}': Composite={comp_score:.4f} (Δ={delta:+.4f} vs baseline).",
            composite_score=comp_score,
            metric_delta=delta,
            diagnostics_bottlenecks=bottlenecks,
            advisory=(
                "REASSESS_RECOMMENDED" if session.reassess_recommended else None
            ),
            artifact_path=str(oof_path.relative_to(self.project_root)).replace(
                "\\", "/"
            ),
            data={
                "exp_id": exp_id,
                "backend": backend,
                "scores": detail_scores,
                "incumbent_utility_gain": incumbent_gain,
                **({"mechanism_warnings": mechanism_warnings} if mechanism_warnings else {}),
            },
            elapsed_seconds=elapsed,
        )

    def _handle_get_next_experiment_id(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        next_num = self.get_next_experiment_num()
        branch = params.get("branch", "feat")
        descriptor = params.get("descriptor", "iteration")
        suggested_id = f"exp{next_num:03d}_{branch}_{descriptor}"
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Next available experiment number is {next_num} (suggested ID: '{suggested_id}').",
            data={
                "next_num": next_num,
                "next_id_prefix": f"exp{next_num:03d}",
                "suggested_exp_id": suggested_id,
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )
