"""Universal Experiment Execution Runner for ML/DL/LLM Competition Harness.

Provides standardized headless execution across:
1. Classical Machine Learning (Tabular / NLP text features with GBDT / Linear models).
2. Deep Learning Transformers (PyTorch / Hugging Face).
3. Modern LLM Prompting & In-Context Learning (via LLMEngine APIs or local endpoints).
4. Validation schemes: K-Fold Cross-Validation, Single Holdout Split, and Sample Probing.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from harness.diagnostics import DiagnosticEngine
from harness.grounding_gate import GroundingGate
from harness.io_utils import (
    get_git_commit_hash,
    save_json,
    set_seed,
)
from harness.plugins import TaskPluginContext, load_task_plugin
from harness.project import HarnessProject
from harness.run_data import RunDataMixin
from harness.run_pipeline import RunPipelineMixin
from harness.task_spec import load_active_task_spec
from harness.tree_journal import TreeJournal
from harness.validator import ExperimentValidator


def merge_configs(base: Dict[str, Any], exp: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge experiment configuration over base configuration."""
    merged = base.copy()
    for k, v in exp.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = merge_configs(merged[k], v)
        else:
            merged[k] = v
    return merged


import importlib
import inspect
import json
import uuid

from harness.artifacts import (
    contract_identity,
    digest,
    ensure_canonical_truth,
    frame_hash,
    mirror_csv,
    seal_file_map,
    publish_run_artifacts,
    sha256,
)
from harness.models import call_model
from harness.model_assets.resolution import (
    enforce_model_admission,
    prepare_or_validate_model_plan,
    resolve_effective_config,
)
from harness.model_assets.store import ModelStore
from harness.oof_revalidation import build_variant_predictions, score_predictions
from harness.evaluation import PredictionBatch, PredictionContractError, validate_prediction_batch


class UniversalRunner(RunDataMixin, RunPipelineMixin):
    """One execution contract for local and packaged remote runs."""

    def __init__(self, cfg, config_path, args):
        self.project = HarnessProject.discover(
            getattr(args, "project_root", None), getattr(args, "task_config", None)
        )
        self.project_root = self.project.root
        self.task_spec = load_active_task_spec(self.project.task_config_path)
        for backend in (getattr(args, "backend", None), self.task_spec.execution_backend):
            if backend is not None and (not isinstance(backend, str) or backend.strip().lower() not in {"local", "modal", "kaggle", "colab"}):
                raise ValueError(f"Unknown execution backend: {backend!r}")
        self.cfg = resolve_effective_config(self.project, cfg, args)
        self.config_path, self.args = config_path, args
        self.model_plan = prepare_or_validate_model_plan(
            self.task_spec,
            self.cfg,
            ModelStore(),
            project=self.project,
        )
        enforce_model_admission(self.model_plan)
        cfg = self.cfg
        self.exp_id = str(cfg.get("experiment", {}).get("id", Path(config_path).stem))
        if (
            Path(self.exp_id).name != self.exp_id
            or self.exp_id in {".", ".."}
            or "/" in self.exp_id
            or "\\" in self.exp_id
        ):
            raise ValueError("Experiment ID must be a simple directory name")
        self.artifacts_dir = self.project.artifacts_dir
        self.run_id = getattr(args, "job_id", None) or uuid.uuid4().hex
        scope_config = {**cfg, "validation": {**self.task_spec.metadata.get("validation", {}), **cfg.get("validation", {})}}
        self.run_kind = "probe" if is_local_only_run(args, scope_config) else "full"
        self.plugin_context = TaskPluginContext(
            self.project_root,
            self.project.task_config_path,
            self.task_spec,
            self.project.plugin_id or "default",
            cfg,
        )
        self.task_plugin = load_task_plugin(self.project.plugin_id, self.plugin_context)
        self.seed = self.task_spec.resolve_seed(cfg.get("runtime", {}).get("seed", 42))
        self.manifest = {}
        self.expected_validation_ids = set()
        self.final_exp_dir = (self.artifacts_dir / self.exp_id if self.run_kind == "full"
                              else self.artifacts_dir / "probes" / self.exp_id / self.run_id)
        if self.final_exp_dir.exists():
            raise ValueError("Refusing to overwrite an existing run; use a new experiment ID. --force cannot overwrite artifacts")
        self.exp_dir = self.artifacts_dir / ".running" / self.run_id / self.exp_id
        self.exp_dir.mkdir(parents=True, exist_ok=False)
        from harness.state_store import read_json_state
        from harness.competition_state import validate_competition_state
        state = read_json_state(self.artifacts_dir / "competition_state.json", default_factory=dict,
                                validate=validate_competition_state)
        if state.get("gates", {}).get("freeze_locked"):
            raise ValueError("Competition is frozen; mutation requires an approved unfreeze")
        # Initialize eagerly so any code path (script adapters, independent
        # validation checks) can reference it before split resolution runs.
        resolved_split_sha256 = None
        self.manifest = {
            "schema_version": 2,
            "provenance_version": 1,
            "provenance": "local_run",
            "run_id": self.run_id,
            "run_kind": self.run_kind,
            "split_sha256": resolved_split_sha256,
            "exp_id": self.exp_id,
            "status": "RUNNING",
            "plugin_id": self.project.plugin_id or "default",
            **contract_identity(self.task_spec, self.task_plugin),
        }
        save_json(self.exp_dir / "artifact_manifest.json", self.manifest)
        save_json(self.exp_dir / "model_lock.json", self.model_plan.to_lock_dict())
        save_json(self.exp_dir / "model_policy_receipt.json", self.model_plan.to_receipt_dict())
        self.manifest["model_lock_digest"] = self.model_plan.lock_digest
        self.manifest["model_policy_status"] = self.model_plan.status
        save_json(self.exp_dir / "artifact_manifest.json", self.manifest)
        self.logger = __import__("logging").getLogger("ai-harness.runner")
        (self.exp_dir / "run.log").write_text("Starting run\n", encoding="utf-8")
        # Shared generic-metric allow-list (single source of truth in
        # harness.evaluation; see GENERIC_ALLOWED_METRICS).
        from harness.evaluation import GENERIC_ALLOWED_METRICS as allowed, metric_name

        if not self.task_plugin.capabilities().get("custom_metrics") and not cfg.get(
            "paths", {}
        ).get("metrics_evaluator") and str(
            self.task_spec.task_type or ""
        ) != "interactive_agent":
            if not self.task_spec.subtasks:
                raise ValueError("Task must declare targets")
            for st in self.task_spec.subtasks.values():
                if metric_name(st.primary_metric) not in allowed.get(
                    st.task_type, set()
                ):
                    raise ValueError("Unsupported task metric at preflight")
        # Aggregate-coverage preflight (runs for generic and custom-hook paths):
        # the generic aggregate scores exactly one (metric, direction) pair and
        # requires it to equal the spec's primary metric/direction. Without a
        # custom metrics_evaluator a mismatch only surfaces after compute, so
        # fail fast here; with a custom hook the hook is authoritative and the
        # same conditions degrade to warnings.
        from harness.evaluation import canonical_direction_conflicts

        _spec_conflict = canonical_direction_conflicts(
            str(self.task_spec.primary_metric or ""),
            str(self.task_spec.direction or ""),
        )
        if _spec_conflict:
            print(f"[ai-harness] WARNING: spec: {_spec_conflict}")
        _active_pairs = {
            (metric_name(st.primary_metric), st.direction)
            for st in self.task_spec.subtasks.values()
            if st.weight > 0
        }
        _spec_pair = (
            metric_name(self.task_spec.primary_metric),
            self.task_spec.direction,
        )
        _mismatch = None
        if len(_active_pairs) > 1:
            _mismatch = (
                f"subtasks mix metrics/directions {sorted(_active_pairs)}; the "
                "generic aggregate can only score a single pair"
            )
        elif _active_pairs and next(iter(_active_pairs)) != _spec_pair:
            _mismatch = (
                f"subtask metric/direction {next(iter(_active_pairs))} does not "
                f"match the spec's primary metric/direction {_spec_pair}"
            )
        # The generic available-metrics table above also covers the "custom
        # metric under a stock task type" case: evaluate() raises
        # "Unsupported metric ... for ..." before scoring. Known at preflight,
        # so it joins the same mismatch handling.
        _unsupported = [
            f"{st.id}: {metric_name(st.primary_metric)} is not a generic metric "
            f"for {st.task_type!r}"
            for st in self.task_spec.subtasks.values()
            if st.weight > 0
            and st.task_type in allowed
            and metric_name(st.primary_metric) not in allowed[st.task_type]
        ]
        if _unsupported:
            _unsupported_msg = "; ".join(_unsupported)
            _mismatch = (
                f"{_mismatch}; {_unsupported_msg}" if _mismatch else _unsupported_msg
            )
        self._skip_generic_base_eval = False
        hook = cfg.get("paths", {}).get("metrics_evaluator")
        if hook:
            print(
                f"[ai-harness] INFO: Custom metric scorer active: "
                f"{self.task_spec.primary_metric} via {hook}"
            )
        if _mismatch:
            _generic_scoring = not self.task_plugin.capabilities().get(
                "custom_metrics"
            )
            if hook or not _generic_scoring:
                # The generic aggregate provably cannot score this spec: its
                # pair gate raises before any metric is computed, so a custom
                # metrics_evaluator is the authoritative scorer. Skip the base
                # evaluation instead of warning "official evaluation failed"
                # on every fold.
                self._skip_generic_base_eval = bool(hook)
                if hook:
                    print(
                        f"[ai-harness] INFO: Generic aggregate scorer skipped: "
                        f"{_mismatch}; the configured custom scorer is authoritative"
                    )
                else:
                    print(
                        f"[ai-harness] WARNING: {_mismatch}; the official score "
                        "will come from the configured custom scorer"
                    )
            else:
                raise ValueError(
                    f"{_mismatch} — align the subtask metric with the spec's "
                    "primary_metric/direction, or declare "
                    "paths.metrics_evaluator in the task spec"
                )
        self.seed = self.task_spec.resolve_seed(cfg.get("runtime", {}).get("seed", 42))
        self.estimator_metadata = []
        if hook:
            from harness.hook_ref import isolated_metrics_hook

            with isolated_metrics_hook(hook, self.project_root) as scorer:
                self.manifest["custom_scorer_sha256"] = digest(inspect.getsource(scorer))

    def _probe_sample_limit(self):
        """Effective subsample size for probe runs (None = full data).

        Precedence: explicit ``--probe-samples`` > 50 when ``--debug`` is set >
        ``validation.sample_limit`` from the experiment config. A single-fold
        run is not subsampled on its own.
        """
        cli = getattr(self.args, "probe_samples", None)
        if cli:
            return int(cli)
        if getattr(self.args, "debug", False):
            return 50
        limit = self.cfg.get("validation", {}).get("sample_limit")
        return int(limit) if limit else None

    def _evaluate(self, truth, predictions):
        result = score_predictions(
            self.task_spec, self.task_plugin, self.plugin_context, self.cfg,
            truth, predictions,
            skip_generic_base_eval=getattr(self, "_skip_generic_base_eval", False),
        )
        if result.get("_evaluation_warnings"):
            self._skip_generic_base_eval = True
            for warning in result["_evaluation_warnings"]:
                print(f"[ai-harness] WARNING: {warning}")
        return result

    def _model_predictions(self, model, frame, variant):
        """Bind positional estimator output once, then validate before normalization."""
        raw = call_model(model, "predict", frame, variant)
        ids = frame[self.task_spec.id_column].tolist()
        if isinstance(raw, PredictionBatch):
            raw = raw.to_mapping()
        elif isinstance(raw, dict):
            raw = {"ids": ids, **raw}
        validate_prediction_batch(self.task_spec, raw, expected_ids=ids, purpose="test")
        normalized = self.task_plugin.normalize_predictions(self.plugin_context, raw)
        normalized = self.task_spec.apply_routing(normalized, len(frame))
        validate_prediction_batch(self.task_spec, normalized, expected_ids=ids, purpose="test")
        return normalized

    def run(self):
        self._reservation = None
        try:
            return self._execute_run()
        except Exception as error:
            if self.manifest.get("status") != "COMPLETED":
                self.manifest.update(status="FAILED", error=str(error))
                save_json(self.exp_dir / "artifact_manifest.json", self.manifest)
            raise
        finally:
            if self._reservation is not None:
                self._reservation.unlink(missing_ok=True)

    def _execute_run(self):
        self.data_frame = self._load_training_data()
        strategy = self.cfg.get("validation", {}).get("strategy", self.task_spec.validation.strategy)
        selected = self._resolve_validation_splits(self.data_frame, strategy)
        partial = {str(p[0]) for p in selected} != {str(p[0]) for p in self._required_validation_splits}
        self.run_kind = "probe" if partial or self._probe_sample_limit() else "full"
        self.manifest["run_kind"] = self.run_kind
        self.final_exp_dir = (self.artifacts_dir / self.exp_id if self.run_kind == "full"
                              else self.artifacts_dir / "probes" / self.exp_id / self.run_id)
        reservations = self.artifacts_dir / ".run-reservations"
        reservations.mkdir(parents=True, exist_ok=True)
        reservation = reservations / (digest(str(self.final_exp_dir)) + ".lock")
        try:
            with reservation.open("x", encoding="utf-8") as stream:
                stream.write(self.run_id)
        except FileExistsError as exc:
            raise ValueError("Run already reserved; use a new experiment ID") from exc
        self._reservation = reservation
        if self.final_exp_dir.exists():
            raise ValueError("Refusing to overwrite an existing run; use a new experiment ID")
        is_remote_container = os.environ.get("AI_HARNESS_REMOTE_KERNEL") == "1"
        remote_capsule = None
        if is_remote_container:
            from harness.decision_rules import validate_remote_research_capsule

            remote_capsule = validate_remote_research_capsule(self.project, self.config_path, self.cfg)
        _, _, receipt = GroundingGate.verify_config(
            self.cfg, config_path=self.config_path, raise_on_error=True, project_root=self.project_root,
            citation_admission_override=(remote_capsule or {}).get("citation_admission") if remote_capsule else None,
        )
        if remote_capsule:
            citation_admission = remote_capsule["citation_admission"]
        else:
            from harness.citation_audit import enforce_citation_admission
            citation_admission = enforce_citation_admission(self.project_root, self.cfg, action="run")
        if citation_admission.get("admission") == "blocked":
            raise ValueError("CITATION_ADMISSION_BLOCKED: " + str(citation_admission.get("reason")))
        receipt["citation_admission"] = citation_admission
        GroundingGate.write_receipt(receipt, self.exp_dir / "GROUNDING_RECEIPT.json")
        set_seed(self.seed)
        self.cfg.setdefault("runtime", {})["seed"] = self.seed
        git_hash = get_git_commit_hash(self.project_root)
        self.cfg["resolved_runtime"] = {
            "git_commit_hash": git_hash,
            "python_version": platform.python_version(),
            "seed": self.seed,
        }
        if self.run_kind == "full":
            from harness.decision_rules import reserve_comparison_slot, validate_remote_research_capsule
            from harness.stagnation import StagnationController
            research = self.cfg.get("research", {})
            self.remote_research_execution = validate_remote_research_capsule(self.project, self.config_path, self.cfg)
            if not (is_remote_container and self.remote_research_execution):
                from harness.macro_research import enforce_retrospective
                enforce_retrospective(self.project, cfg=self.cfg,
                    recovery_probe=bool(research.get("recovery_probe_id")))
                blocker = StagnationController(self.project).check_action("run_full_validation",
                    recovery_probe_id=research.get("recovery_probe_id"), candidate_id=self.cfg["experiment"]["id"],
                    insight_id=research.get("insight_id"), probe_plan_id=research.get("probe_plan_id"),
                    decision_rule_id=research.get("decision_rule_id"))
                if blocker:
                    raise ValueError("STAGNATION_PAUSE: " + blocker["message"])
                reserve_comparison_slot(self.project, self.task_spec, self.cfg, plugin=self.task_plugin,
                                        resolved_scope={"resolved": True, "complete_selection": True})
        (self.exp_dir / "run_config.yaml").write_text(
            yaml.safe_dump(self.cfg, sort_keys=False), encoding="utf-8"
        )
        frame = self.data_frame
        approach = self.cfg.get("experiment", {}).get("approach", "ml_classical")
        execution_mode = self.cfg.get("execution", {}).get("mode") or ("script" if approach in {"script", "custom_script"} else "built_in")
        if execution_mode == "pipeline":
            if approach not in {"script", "custom_script"}:
                raise ValueError(
                    "Pipeline execution requires experiment.approach 'script' or 'custom_script'"
                )
        elif execution_mode != "script" and approach not in {"ml_classical", "ml", "dl", "llm_peft", "llm_prompt"}:
            raise ValueError(f"Unsupported approach {approach}")
        if approach in {"dl", "llm_peft"} and execution_mode not in {"script", "pipeline"} and not (
            self.cfg.get("model", {}).get("factory")
            or self.task_plugin.capabilities()["custom_model_factory"]
        ):
            raise ValueError("This approach requires an implemented task model factory")
        self.data_frame = frame
        self.manifest["data_sha256"] = frame_hash(frame)
        self.manifest["resolved_config_sha256"] = sha256(
            self.exp_dir / "run_config.yaml"
        )
        strategy = self.cfg.get("validation", {}).get(
            "strategy", self.task_spec.validation.strategy
        )
        if execution_mode == "script":
            return self._run_custom_script(frame, strategy, git_hash)
        if execution_mode == "pipeline":
            return self._run_pipeline(frame, strategy, git_hash)
        return (
            self._run_llm_prompting(frame, git_hash)
            if approach == "llm_prompt"
            else self._run_model_training(frame, strategy, git_hash)
        )

    def _get_model_factory(self):
        path = self.cfg.get("model", {}).get("factory")
        if path:
            mod, name = path.rsplit(".", 1)
            factory = getattr(importlib.import_module(mod), name)
            signature = inspect.signature(factory)
            declared = self.cfg.get("model", {}).get("factory_context")
            if declared not in {None, "none", "task_spec", "plugin_context"}:
                raise ValueError("factory_context must be none, task_spec, or plugin_context")
            context_key = declared if declared != "none" else None
            if declared is None:
                context_key = next((key for key in ("task_spec", "plugin_context")
                                    if key in signature.parameters), None)
            if context_key is None:
                return factory  # legacy factory(name, **params)

            value = self.task_spec if context_key == "task_spec" else self.plugin_context
            parameter = signature.parameters.get(context_key)
            first = next(iter(signature.parameters), None)
            positional = (parameter is None or
                          (first == context_key and parameter.kind in
                           (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)))

            def with_context(model_name, **params):
                if context_key in params:
                    raise ValueError(f"Model params cannot override injected {context_key}")
                args = (value, model_name) if positional else (model_name,)
                kwargs = params if positional else {**params, context_key: value}
                signature.bind(*args, **kwargs)
                # Do not catch TypeError from inside the factory or retry it.
                return factory(*args, **kwargs)

            return with_context
        from harness.models import create_model

        return lambda name, **params: create_model(
            self.task_spec, name, **params
        )

    def _progress(self, message):
        line = f"[ai-harness:{self.exp_id}] {message}"
        print(line, flush=True)
        with (self.exp_dir / "run.log").open("a", encoding="utf-8") as log:
            log.write(line + "\n")

    def _record_predictions(self, dev, predictions, fold, variant):
        fold_id = int(fold) if isinstance(fold, (int, np.integer)) else fold
        records = []
        for i in range(len(dev)):
            record = {
                self.task_spec.id_column: dev[self.task_spec.id_column].iloc[i],
                "fold": fold_id,
                "input_variant": variant,
            }
            for key, value in predictions.items():
                if key == "ids":
                    continue
                if key.startswith("classes_"):
                    record[key] = json.dumps(list(value), default=str)
                else:
                    if len(value) != len(dev):
                        raise ValueError(f"Prediction coverage mismatch for {key}")
                    item = value[i]
                    column = (
                        key if key.startswith(("pred_", "proba_")) else "pred_" + key
                    )
                    record[column] = (
                        json.dumps(np.asarray(item).tolist())
                        if isinstance(item, (list, np.ndarray))
                        else item
                    )
                    # Float decomposition for downstream agent stacking/blending ergonomics
                    if column.startswith("proba_") and isinstance(item, (list, np.ndarray)):
                        item_arr = np.asarray(item)
                        target_name = column.replace("proba_", "")
                        class_key = f"classes_{target_name}"
                        c_order = predictions.get(class_key)
                        if c_order and len(c_order) == len(item_arr):
                            for c_idx, c_label in enumerate(c_order):
                                clean_lbl = str(c_label).replace(" ", "_")
                                record[f"{column}_{clean_lbl}"] = float(item_arr[c_idx])
                        else:
                            for c_idx in range(len(item_arr)):
                                record[f"{column}_{c_idx}"] = float(item_arr[c_idx])
                        if len(item_arr) == 2 and f"{column}_1" not in record:
                            record[f"{column}_1"] = float(item_arr[1])
            records.append(record)
        return records

    def _run_custom_script(self, df, val_strategy, git_hash):
        """Execute user/agent-defined script (PyTorch, DL, custom pipeline) while enforcing harness audit gates."""
        import subprocess

        exec_cfg = self.cfg.get("execution", {})
        script_path_str = exec_cfg.get("entrypoint") or self.cfg.get("experiment", {}).get("entrypoint")
        if not script_path_str:
            raise ValueError("Script execution requires 'execution.entrypoint' in experiment config")

        script_path = Path(script_path_str)
        if not script_path.is_absolute():
            script_path = self.project_root / script_path
        if not script_path.exists():
            raise FileNotFoundError(f"Custom script entrypoint '{script_path}' not found")

        # 1. Resolve validation splits and audit expected validation IDs
        truth, validation_env = self._prepare_script_validation(df, val_strategy)

        # 2. Resolve test dataframe if test_path declared
        test_df = None
        if self.task_spec.test_path:
            tp = Path(self.task_spec.test_path)
            if not tp.is_absolute():
                tp = self.project_root / tp
            if tp.exists():
                try:
                    test_df = self.task_spec.load_dataset_split("test", project_root=self.project_root)
                except Exception:
                    test_df = None

        # 3. Export splits
        splits_file = self.exp_dir / "splits.tsv"
        id_col = self.task_spec.id_column

        # 3. Environment & command setup
        child_env = os.environ.copy()
        child_env.update(validation_env)
        python_bin = str(Path(sys.executable).parent)
        child_env["PATH"] = python_bin + os.pathsep + child_env.get("PATH", "")
        child_env["HARNESS_EXP_ID"] = self.exp_id
        child_env["HARNESS_EXP_DIR"] = str(self.exp_dir)
        child_env["HARNESS_PROJECT_ROOT"] = str(self.project_root)
        child_env["HARNESS_RUN_CONFIG"] = str(self.exp_dir / "run_config.yaml")
        child_env["HARNESS_TASK_CONFIG"] = str(self.project.task_config_path)
        child_env["HARNESS_SEED"] = str(self.seed)
        if splits_file.exists():
            child_env["HARNESS_SPLIT_FILE"] = str(splits_file)

        cmd = [
            sys.executable,
            str(script_path),
            "--exp-dir", str(self.exp_dir),
            "--config", str(self.exp_dir / "run_config.yaml"),
        ]
        extra_args = exec_cfg.get("args") or []
        if isinstance(extra_args, list):
            cmd.extend([str(a) for a in extra_args])

        self._progress(f"Launching custom script adapter: {' '.join(cmd)}")
        start_time = time.monotonic()
        stream = exec_cfg.get("stream_output", True)
        if stream:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            output_lines = []
            if proc.stdout:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    output_lines.append(line)
            proc.wait()
            if proc.returncode != 0:
                err_msg = "".join(output_lines[-100:]).strip() or f"Exited with code {proc.returncode}"
                raise RuntimeError(f"Custom script execution failed:\n{err_msg}")
        else:
            res = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                env=child_env,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                err_msg = f"{res.stdout or ''}\n{res.stderr or ''}".strip() or f"Exited with code {res.returncode}"
                raise RuntimeError(f"Custom script execution failed:\n{err_msg}")

        # 4. Verify output artifacts
        from harness.evaluation import read_prediction_frame

        oof_path = self.exp_dir / "oof_predictions.csv"
        if not oof_path.exists():
            pred_fallback = self.exp_dir / "predictions.csv"
            if pred_fallback.exists():
                oof_df = read_prediction_frame(pred_fallback, expected_ids=truth[id_col], id_column=id_col)
                oof_df.to_csv(oof_path, index=False)
            else:
                raise FileNotFoundError(f"Custom script must generate '{oof_path.name}' in target experiment dir")

        oof_df = read_prediction_frame(oof_path, expected_ids=truth[id_col], id_column=id_col)
        if id_col not in oof_df.columns:
            raise ValueError(f"OOF predictions file missing ID column '{id_col}'")

        # 5. Extract predictions and align with evaluation truth
        from harness.script_predictions import align_prediction_ids

        merged_oof = align_prediction_ids(oof_df, truth[id_col], id_col, kind="OOF")

        variant = "script"
        self.selection_variant = variant
        records = []
        for i in range(len(merged_oof)):
            row = merged_oof.iloc[i]
            rec = {
                id_col: row[id_col],
                "fold": self._script_fold_by_id[row[id_col]],
                "input_variant": variant,
            }
            for target in self.task_spec.subtasks.keys():
                col_name = f"pred_{target}" if f"pred_{target}" in row else target
                if col_name in row:
                    rec[f"pred_{target}"] = row[col_name]
                if f"proba_{target}" in row:
                    rec[f"proba_{target}"] = row[f"proba_{target}"]
                if f"classes_{target}" in row:
                    rec[f"classes_{target}"] = row[f"classes_{target}"]
            records.append(rec)

        elapsed = time.monotonic() - start_time
        details = [{
            "input_variant": variant,
            "dev_fold": "all",
            "train_rows": self._script_training_rows,
            "dev_rows": len(truth),
            "fit_time_seconds": elapsed,
        }]
        rows = [{
            "input_variant": variant,
            "dev_fold": "all",
            "primary_score": 0.0,
        }]

        fold_test_preds = []
        test_pred_path = self.exp_dir / "test_predictions.csv"
        if test_pred_path.exists() and test_df is not None:
            t_df = read_prediction_frame(test_pred_path, expected_ids=test_df[id_col], id_column=id_col)
            from harness.script_predictions import extract_test_predictions

            cand_test = extract_test_predictions(t_df, self.task_spec, expected_ids=test_df[id_col])
            fold_test_preds.append(cand_test)

        self.estimator_metadata.append({
            "class": "CustomScriptAdapter",
            "script": str(script_path),
            "args": extra_args,
        })

        return self._save_and_finalize(
            truth, details, rows, records, git_hash, test_df=test_df, fold_test_preds=fold_test_preds
        )

    def _run_model_training(self, df, val_strategy, git_hash):
        variants = self.cfg.get("data", {}).get("input_variants") or list(
            self.task_spec.inputs_dict
        )
        if not variants:
            raise ValueError("No input variants declared")
        selected = self.cfg.get("data", {}).get("selection_variant")
        if len(variants) > 1 and selected not in variants:
            raise ValueError("Multiple variants require data.selection_variant")
        self.selection_variant = selected or variants[0]

        test_df = None
        test_path_val = self.task_spec.test_path
        if test_path_val:
            tp = Path(test_path_val)
            if not tp.is_absolute():
                tp = self.project_root / tp
            if tp.exists():
                try:
                    test_df = self.task_spec.load_dataset_split("test", project_root=self.project_root)
                except Exception:
                    test_df = None

        if test_df is not None:
            id_col = self.task_spec.id_column
            if (
                id_col not in test_df
                or test_df[id_col].isna().any()
                or test_df[id_col].duplicated().any()
            ):
                raise ValueError("Test set requires declared unique, non-null IDs")

        details, rows, records, truths = [], [], [], []
        fold_test_preds = []
        for fold, train, dev in self._resolve_validation_splits(df, val_strategy):
            self._progress(f"Fold {fold} started: train={len(train)}, dev={len(dev)}")
            partitions = [("all", train, dev)]
            partition = self.cfg.get("data", {}).get("partition_column")
            if partition:
                if partition not in df:
                    raise ValueError("Partition column is missing")
                partitions = [
                    (
                        int(p) if isinstance(p, (int, np.integer)) else p,
                        train[train[partition] == p],
                        dev[dev[partition] == p],
                    )
                    for p in sorted(df[partition].dropna().unique())
                    if len(dev[dev[partition] == p])
                ]
            fold_partition_test_preds = []
            for part, tr, dv in partitions:
                if tr.empty:
                    raise ValueError("Partition has no training data")
                limit = self._probe_sample_limit()
                if limit:
                    tr = tr.sample(n=min(len(tr), limit), random_state=self.seed)
                    dv = dv.head(limit)
                truths.append(dv)
                for variant in variants:
                    config = self.cfg.get("model", {})
                    model = self.task_plugin.build_model(
                        self.plugin_context,
                        config.get("name", "baseline"),
                        config.get("params", {}),
                    )
                    if model is None:
                        model = self._get_model_factory()(
                            config.get("name", "baseline"), **config.get("params", {})
                        )
                    if hasattr(model, "seed"):
                        model.seed = self.seed
                    start = time.monotonic()
                    call_model(model, "fit", tr, variant)
                    ExperimentValidator.assert_trainable_parameter_limit(
                        model,
                        max_params=self.cfg.get("constraints", {}).get(
                            "max_params_limit"
                        ),
                    )
                    pred = self._model_predictions(model, dv, variant)

                    if test_df is not None and variant == self.selection_variant:
                        if part == "all":
                            t_df_part = test_df
                        elif partition and partition in test_df:
                            t_df_part = test_df[test_df[partition] == part]
                        else:
                            t_df_part = None

                        if t_df_part is not None and not t_df_part.empty:
                            t_pred = self._model_predictions(model, t_df_part, variant)
                            if part == "all":
                                fold_test_preds.append(t_pred)
                            else:
                                fold_partition_test_preds.append((part, t_df_part[self.task_spec.id_column].tolist(), t_pred))

                    evaluation = self._evaluate(dv, pred)
                    part_id = int(part) if isinstance(part, (int, np.integer)) else part
                    fold_id = int(fold) if isinstance(fold, (int, np.integer)) else fold
                    detail = {
                        "experiment_id": self.exp_id,
                        "input_variant": variant,
                        "dev_fold": fold_id,
                        "partition": part_id,
                        "train_rows": len(tr),
                        "dev_rows": len(dv),
                        "fit_time_seconds": time.monotonic() - start,
                        **evaluation,
                    }
                    details.append(detail)
                    self._progress(f"Fold {fold}, partition={part}, input={variant} completed: "
                                   f"{self.task_spec.primary_metric}={evaluation['primary_score']:.6f}")
                    rows.append(
                        {
                            k: (
                                int(v)
                                if isinstance(v, (int, np.integer))
                                else float(v)
                                if isinstance(v, (float, np.floating))
                                else v
                            )
                            for k, v in detail.items()
                            if isinstance(v, (str, int, float, np.integer, np.floating))
                        }
                    )
                    records.extend(self._record_predictions(dv, pred, fold_id, variant))
                    self.estimator_metadata.append(
                        getattr(
                            model, "estimator_metadata", {"class": type(model).__name__}
                        )
                    )
            if fold_partition_test_preds and test_df is not None:
                covered = [item for _, ids, _ in fold_partition_test_preds for item in ids]
                if len(covered) != len(set(covered)) or set(covered) != set(test_df[self.task_spec.id_column]):
                    raise PredictionContractError("Test partitions overlap or leave uncovered IDs")
                combined_fold_test = {"ids": test_df[self.task_spec.id_column].tolist()}
                for target, st in self.task_spec.subtasks.items():
                    if any("proba_" + target in p[2] for p in fold_partition_test_preds):
                        sample_proba = next(p[2]["proba_" + target] for p in fold_partition_test_preds if "proba_" + target in p[2])
                        n_cls = sample_proba.shape[1] if hasattr(sample_proba, "shape") and len(sample_proba.shape) > 1 else len(sample_proba[0])
                        full_proba = np.zeros((len(test_df), n_cls), dtype=float)
                        for _, idxs, p_dict in fold_partition_test_preds:
                            if "proba_" + target in p_dict:
                                locs = pd.Index(test_df[self.task_spec.id_column]).get_indexer(idxs)
                                full_proba[locs] = p_dict["proba_" + target]
                        combined_fold_test["proba_" + target] = full_proba
                    if any("classes_" + target in p[2] for p in fold_partition_test_preds):
                        combined_fold_test["classes_" + target] = next(p[2]["classes_" + target] for p in fold_partition_test_preds if "classes_" + target in p[2])

                    full_preds = [None] * len(test_df)
                    for _, idxs, p_dict in fold_partition_test_preds:
                        sub_preds = p_dict.get("pred_" + target, p_dict.get(target))
                        if sub_preds is not None:
                            locs = pd.Index(test_df[self.task_spec.id_column]).get_indexer(idxs)
                            for loc, val in zip(locs, sub_preds):
                                full_preds[loc] = val
                    combined_fold_test["pred_" + target] = full_preds
                validate_prediction_batch(self.task_spec, combined_fold_test,
                    expected_ids=test_df[self.task_spec.id_column], purpose="test")
                fold_test_preds.append(combined_fold_test)
        truth = pd.concat(truths).drop_duplicates(self.task_spec.id_column)
        return self._save_and_finalize(
            truth, details, rows, records, git_hash, test_df=test_df, fold_test_preds=fold_test_preds
        )

    def _run_llm_prompting(self, df, git_hash):
        from harness.llm_engine import LLMEngine

        config = self.cfg.get("llm", {})
        records, details, truths = [], [], []
        self.selection_variant = "llm_prompt"
        strategy = self.cfg.get("validation", {}).get(
            "strategy", self.task_spec.validation.strategy
        )
        targets = {s.column or key for key, s in self.task_spec.subtasks.items()}
        targets.update((s.column_prefix or "") + label for s in self.task_spec.subtasks.values()
                       if s.task_type == "multilabel_classification" for label in s.labels)
        targets.update(c for s in self.task_spec.subtasks.values() if s.column_prefix
                       for c in df.columns if c.startswith(s.column_prefix))
        inputs = {column for variant in self.task_spec.inputs_dict.values()
                  for column in variant.source_columns}
        if inputs & targets:
            raise ValueError("Declared LLM inputs overlap ground-truth target columns")
        from string import Formatter

        template_fields = {field for template in (config.get("prompt_template", "{text}"),
                           config.get("system_prompt", "")) for _, field, _, _ in Formatter().parse(template)
                           if field}
        if template_fields & targets:
            raise ValueError("LLM prompt references ground-truth labels")
        for fold, train, dev in self._resolve_validation_splits(df, strategy):
            self._progress(f"LLM fold {fold} started: dev={len(dev)}")
            limit = self._probe_sample_limit()
            if limit:
                dev = dev.head(limit)
            truths.append(dev)
            predictions = {key: [] for key in self.task_spec.subtasks}
            for _, row in dev.iterrows():
                features = {k: row[k] for k in inputs if k in row and k not in targets}
                system, user = LLMEngine.format_prompt(
                    config.get("prompt_template", "{text}"),
                    features,
                    config.get("system_prompt", ""),
                    config.get("few_shot_examples", []),
                    config.get("use_cot", False),
                )
                if any("{" + c + "}" in user for c in targets):
                    raise ValueError("LLM prompt references ground-truth labels")
                response = LLMEngine.generate_completion(
                    provider=config.get("provider", "gemini"),
                    model_name=config.get("model_name", "gemini-2.0-flash"),
                    system_prompt=system,
                    user_prompt=user,
                    temperature=config.get("temperature", 0),
                    max_tokens=config.get("max_tokens", 512),
                    top_p=config.get("top_p", 0.95),
                    base_url=config.get("api_base_url"),
                )
                text = response.get("text", "").strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    raise ValueError("LLM response is not valid JSON")
                if not isinstance(parsed, dict):
                    raise ValueError("LLM output must be an object")
                for key, st in self.task_spec.subtasks.items():
                    value = next(
                        (parsed[k] for k in [key, st.column] if k and k in parsed), None
                    )
                    if value is None and len(predictions) == 1:
                        value = parsed.get("prediction", parsed.get("label"))
                    if value is None:
                        raise ValueError(f"LLM output omitted {key}")
                    predictions[key].append(value)
            predictions = self.task_spec.apply_routing(predictions, len(dev))
            evaluation = self._evaluate(dev, predictions)
            self._progress(f"LLM fold {fold} completed: {self.task_spec.primary_metric}={evaluation['primary_score']:.6f}")
            fold_id = int(fold) if isinstance(fold, (int, np.integer)) else fold
            details.append(
                {
                    "experiment_id": self.exp_id,
                    "input_variant": "llm_prompt",
                    "dev_fold": fold_id,
                    **evaluation,
                }
            )
            records.extend(
                self._record_predictions(dev, predictions, fold_id, "llm_prompt")
            )
        return self._save_and_finalize(
            pd.concat(truths).drop_duplicates(self.task_spec.id_column),
            details,
            [],
            records,
            git_hash,
        )

    def _save_and_finalize(self, truth, details, rows, records, git_hash, test_df=None, fold_test_preds=None):
        oof = pd.DataFrame(records)
        from harness.validation_scope import scope_record
        key = self.task_spec.id_column
        limit = self._probe_sample_limit()
        partitions = [{"fold": f, "train_ids": t[key].tolist(), "validation_ids": v[key].tolist()}
                      for f, t, v in self._required_validation_splits]
        selected_partitions = [{"fold": f, "train_ids": t[key].tolist(), "validation_ids": v.head(limit)[key].tolist() if limit else v[key].tolist()}
                               for f, t, v in self._resolved_validation_splits]
        save_json(self.exp_dir / "validation_partitions.json", {"schema_version": 1, "id_column": key, "run_kind": self.run_kind,
            "sample_limit": limit, "required_partitions": partitions, "partitions": selected_partitions})
        observed = oof[oof.input_variant == self.selection_variant]
        self.manifest["validation_scope"] = scope_record(partitions, [p["fold"] for p in selected_partitions],
            observed[key].tolist(), observed["fold"].unique().tolist(), sampled=bool(limit))
        if self.run_kind == "full" and not self.manifest["validation_scope"]["complete"]:
            raise ValueError("Full validation protocol is incomplete")
        variants = {}
        for variant in oof.input_variant.unique():
            selected = oof[oof.input_variant == variant].copy()
            key = self.task_spec.id_column
            if (
                self.run_kind == "full"
                and set(selected[key]) != self.expected_validation_ids
            ):
                raise ValueError("Full validation prediction coverage is incomplete")
            if selected[key].duplicated().any():
                raise ValueError("Duplicate OOF IDs within input variant")
            merged = selected[[key]].merge(
                truth, on=key, how="left", validate="one_to_one"
            )
            predictions = build_variant_predictions(selected, self.task_spec)
            variants[variant] = self._evaluate(merged, predictions)
        aggregate = variants[self.selection_variant]
        model_name = self.cfg.get("model", {}).get("name", "baseline")
        model_family = self.cfg.get("model", {}).get("family")
        if not model_family:
            m_lower = str(model_name).lower()
            if any(k in m_lower for k in ["lightgbm", "lgbm", "xgboost", "xgb", "catboost"]):
                model_family = "gbdt"
            elif any(k in m_lower for k in ["random_forest", "randomforest", "rf"]):
                model_family = "random_forest"
            elif any(k in m_lower for k in ["roberta", "deberta", "bert"]):
                model_family = "transformer"
            elif any(k in m_lower for k in ["llm", "llama", "qwen"]):
                model_family = "llm"
            else:
                model_family = self.cfg.get("task", {}).get("model_family") or "linear"

        result = {
            "schema_version": 2,
            "experiment_id": self.exp_id,
            "selection_variant": self.selection_variant,
            "model": model_name,
            "model_family": model_family,
            **aggregate,
            "variants": variants,
            "fold_metrics": details,
        }
        save_json(self.exp_dir / "metrics.json", result)
        if rows:
            for r in rows:
                if r.get("dev_fold") == "all" and r.get("input_variant") in variants:
                    r["primary_score"] = variants[r["input_variant"]]["primary_score"]
        summary = pd.DataFrame(
            rows
            or [
                {
                    "input_variant": d["input_variant"],
                    "dev_fold": (
                        int(d["dev_fold"])
                        if isinstance(d["dev_fold"], (int, np.integer))
                        else d["dev_fold"]
                    ),
                    "primary_score": d["primary_score"],
                }
                for d in details
            ]
        )
        summary.to_csv(self.exp_dir / "summary.csv", index=False)
        # predictions.csv is a byte-identical copy of the OOF frame: store it as
        # a hardlink mirror (0 extra bytes), falling back to a plain write when
        # hardlinks are unavailable.
        oof_path = self.exp_dir / "oof_predictions.csv"
        oof.to_csv(oof_path, index=False)
        if not mirror_csv(oof_path, self.exp_dir / "predictions.csv"):
            oof.to_csv(self.exp_dir / "predictions.csv", index=False)
        # evaluation_truth.csv is shared by every run: mirror a content-addressed
        # canonical master so the truth bytes are stored once per truth content.
        canonical_truth = ensure_canonical_truth(self.artifacts_dir, truth)
        if not mirror_csv(canonical_truth, self.exp_dir / "evaluation_truth.csv"):
            truth.to_csv(self.exp_dir / "evaluation_truth.csv", index=False)
        try:
            oof.to_parquet(self.exp_dir / "oof_predictions.parquet", index=False)
        except Exception:
            pass

        if test_df is not None and fold_test_preds:
            id_col = self.task_spec.id_column
            for batch in fold_test_preds:
                validate_prediction_batch(self.task_spec, batch, expected_ids=test_df[id_col], purpose="test")
            final_test_pred = {"ids": test_df[id_col].tolist()}
            for target, st in self.task_spec.subtasks.items():
                if st.task_type == "interactive_agent":
                    from harness.structured_predictions import canonical_episode

                    if len(fold_test_preds) != 1:
                        raise PredictionContractError("Provide one task-aggregated interactive test prediction per ID")
                    batch = fold_test_preds[0]
                    values = batch.get("pred_" + target, batch.get(target))
                    final_test_pred["pred_" + target] = [canonical_episode(v) for v in values]
                    continue
                class_order = None
                orders = [
                    (json.loads(f["classes_" + target]) if isinstance(f.get("classes_" + target), str) else f.get("classes_" + target))
                    for f in fold_test_preds
                    if "classes_" + target in f
                ]
                if orders:
                    if any(order != orders[0] for order in orders):
                        raise PredictionContractError("Class order changed across test folds")
                    class_order = orders[0]
                    final_test_pred["classes_" + target] = class_order

                all_have_proba = all("proba_" + target in f for f in fold_test_preds)
                if all_have_proba:
                    probas = [
                        np.asarray([json.loads(v) if isinstance(v, str) else v for v in f["proba_" + target]], dtype=float)
                        for f in fold_test_preds
                    ]
                    avg_proba = np.mean(probas, axis=0)
                    final_test_pred["proba_" + target] = avg_proba
                    if st.task_type in ("regression", "ranking"):
                        preds = [np.asarray(f.get("pred_" + target, f.get(target)), dtype=float) for f in fold_test_preds]
                        final_test_pred["pred_" + target] = np.mean(preds, axis=0).tolist()
                    elif st.task_type == "multilabel_classification":
                        final_test_pred["pred_" + target] = (avg_proba > 0.5).astype(int).tolist()
                    else:
                        if class_order and len(class_order) == avg_proba.shape[1]:
                            final_test_pred["pred_" + target] = np.asarray(class_order)[avg_proba.argmax(axis=1)].tolist()
                        else:
                            final_test_pred["pred_" + target] = avg_proba.argmax(axis=1).tolist()
                else:
                    if st.task_type in ("regression", "ranking"):
                        preds = [np.asarray(f.get("pred_" + target, f.get(target)), dtype=float) for f in fold_test_preds]
                        final_test_pred["pred_" + target] = np.mean(preds, axis=0).tolist()
                    elif st.task_type == "multilabel_classification":
                        preds = [
                            np.asarray([json.loads(v) if isinstance(v, str) else v for v in f.get("pred_" + target, f.get(target))], dtype=float)
                            for f in fold_test_preds
                        ]
                        avg = np.mean(preds, axis=0)
                        final_test_pred["pred_" + target] = (avg > 0.5).astype(int).tolist()
                    else:
                        preds = [f.get("pred_" + target, f.get(target)) for f in fold_test_preds]
                        order = list(class_order) if class_order else []
                        n_samples = len(test_df)
                        voted = []
                        for i in range(n_samples):
                            s_preds = [p[i] for p in preds]
                            if order:
                                counts = {c: s_preds.count(c) for c in order}
                                voted.append(max(order, key=lambda c: counts[c]))
                            elif len(s_preds) == 1:
                                voted.append(s_preds[0])
                            else:
                                from collections import Counter

                                def _to_hashable(val):
                                    if isinstance(val, (list, dict)):
                                        return json.dumps(val, sort_keys=True)
                                    return val

                                h_preds = [_to_hashable(x) for x in s_preds]
                                most_common_h = Counter(h_preds).most_common(1)[0][0]
                                idx = h_preds.index(most_common_h)
                                voted.append(s_preds[idx])
                        final_test_pred["pred_" + target] = voted

            validate_prediction_batch(self.task_spec, final_test_pred, expected_ids=test_df[id_col], purpose="test")
            test_out = pd.DataFrame({id_col: test_df[id_col].values})
            for target, st in self.task_spec.subtasks.items():
                if "proba_" + target in final_test_pred:
                    test_out["proba_" + target] = [json.dumps(np.asarray(x).tolist()) for x in final_test_pred["proba_" + target]]
                    avg_p = np.asarray(final_test_pred["proba_" + target])
                    c_order = final_test_pred.get("classes_" + target)
                    if hasattr(avg_p, "ndim") and avg_p.ndim > 1:
                        if c_order and len(c_order) == avg_p.shape[1]:
                            for c_idx, c_label in enumerate(c_order):
                                clean_lbl = str(c_label).replace(" ", "_")
                                test_out[f"proba_{target}_{clean_lbl}"] = avg_p[:, c_idx]
                        else:
                            for c_idx in range(avg_p.shape[1]):
                                test_out[f"proba_{target}_{c_idx}"] = avg_p[:, c_idx]
                        if avg_p.shape[1] == 2 and f"proba_{target}_1" not in test_out.columns:
                            test_out[f"proba_{target}_1"] = avg_p[:, 1]
                if "classes_" + target in final_test_pred:
                    test_out["classes_" + target] = json.dumps(np.asarray(final_test_pred["classes_" + target]).tolist())
                p_val = final_test_pred["pred_" + target]
                if isinstance(p_val, (list, np.ndarray)) and st.task_type == "multilabel_classification":
                    test_out["pred_" + target] = [json.dumps(np.asarray(x).tolist()) for x in p_val]
                elif isinstance(p_val, (list, np.ndarray)):
                    try:
                        test_out["pred_" + target] = np.asarray(p_val).tolist()
                    except ValueError:
                        test_out["pred_" + target] = [json.dumps(x) if not isinstance(x, (int, float, str)) else x for x in p_val]
                else:
                    test_out["pred_" + target] = p_val.item() if hasattr(p_val, "item") else p_val
                raw_col = st.column or target
                if raw_col not in test_out:
                    test_out[raw_col] = test_out["pred_" + target]

            test_out.to_csv(self.exp_dir / "test_predictions.csv", index=False)
            self.manifest["prediction_splits"] = {"test_predictions.csv": "test"}

        (self.exp_dir / "EXPERIMENT_CARD.md").write_text(
            f"# {self.exp_id}\n\n{aggregate['primary_metric']}: {aggregate['primary_score']} ({aggregate['direction']})\n",
            encoding="utf-8",
        )
        try:
            DiagnosticEngine.save_diagnostics_bundle(
                truth,
                oof[oof.input_variant == self.selection_variant],
                self.exp_dir,
                self.exp_id,
                task_spec=self.task_spec,
            )
            result["diagnostics_status"] = "COMPLETED"
        except Exception as error:
            result["diagnostics_status"] = "FAILED"
            result["diagnostics_error"] = str(error)
        save_json(self.exp_dir / "metrics.json", result)
        # Seal the full recursive file surface (nested run logs included):
        # bare names for top-level files, POSIX relpaths for nested ones.
        from harness.io_utils import json_default_serializer
        estimator = json.loads(json.dumps(self.estimator_metadata, default=json_default_serializer),
                               parse_constant=lambda value: {"nonfinite_float": value})
        self.manifest.update(
            status="COMPLETED",
            submission_eligible=False,
            eligible=True,
            submission_reason_codes=["PROMOTION_EVALUATION_REQUIRED"],
            estimator=estimator,
            files=seal_file_map(self.exp_dir),
        )
        save_json(self.exp_dir / "artifact_manifest.json", self.manifest)
        publication = publish_run_artifacts(self.exp_dir, self.final_exp_dir,
            task_spec=self.task_spec, plugin=self.task_plugin, expected={"exp_id": self.exp_id, "run_id": self.run_id},
            project_root=self.project_root, run_kind=self.run_kind)
        self.publication_disposition = publication.disposition
        staging_dir = self.exp_dir
        self.exp_dir = publication.destination
        import shutil
        staging_dir.resolve().relative_to((self.artifacts_dir / ".running").resolve())
        shutil.rmtree(staging_dir)
        if self.run_kind == "full":
            journal = TreeJournal(
                project_root=self.project_root,
                journal_path=self.artifacts_dir / "journal.json",
                artifacts_dir=self.artifacts_dir,
                task_spec=self.task_spec,
                task_plugin=self.task_plugin,
            )
            try:
                journal.sync_from_artifacts()
            except Exception as error:
                raise RuntimeError(f"POST_PUBLICATION_INDEXING_FAILED: completed run retained at {self.exp_dir}") from error
            research = self.cfg.get("research", {})
            if research.get("decision_rule_id") and not getattr(self, "remote_research_execution", False):
                from harness.decision_rules import evaluate_decision_rule, load_registration
                registration = load_registration(self.project, research["decision_rule_id"])
                evaluate_decision_rule(registration["rule"],
                    {"kind": "full_run", "id": self.exp_id, "partition": self.cfg.get("validation", {}).get("partition", "oof")},
                    project=self.project, task_spec=self.task_spec, plugin=self.task_plugin, registration=registration)
        return result


Runner = UniversalRunner


def build_parser() -> argparse.ArgumentParser:
    """Build and return CLI argument parser for universal training runner."""
    parser = argparse.ArgumentParser(
        description="Universal Competition Experiment Runner"
    )
    parser.add_argument("--unbuffered", action="store_true",
                        help="Flush redirected stdout/stderr immediately; fold progress always flushes")
    parser.add_argument(
        "--project-root", type=str, default=None, help="Competition workspace root"
    )
    parser.add_argument(
        "--task-config", type=str, default=None, help="Task specification YAML"
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="Persistent dashboard/Agent Bridge job ID",
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to experiment config YAML"
    )
    parser.add_argument(
        "--base-config", type=str, default=None, help="Path to base config YAML"
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Target fold index to train (smoke test / probe)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Debug mode with subsampled data"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Accepted for backwards compatibility; sealed experiment "
            "artifacts are NEVER overwritten. Use a new experiment ID "
            "(see --force-import for the separate import-mismatch override)."
        ),
    )
    parser.add_argument(
        "--force-import",
        action="store_true",
        help="Force import Kaggle artifacts even if non-critical identity mismatches occur",
    )
    parser.add_argument(
        "--probe-samples", type=int, default=None, help="Probe sample count limit"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["local", "modal", "kaggle", "colab"],
        help=(
            "Execution backend. Omit to use the task contract default "
            "(task.execution.backend) when declared, else 'local'. A locked "
            "contract (task.execution.locked: true) rejects other backends."
        ),
    )
    parser.add_argument(
        "--skip-leaderboard",
        action="store_true",
        help="Do not write the project leaderboard",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="(cloud backends only) Build and print the dispatch plan without pushing or consuming cloud quota",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Run remote cloud job in detached mode (e.g. Modal) and return immediately without keeping the local process alive",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        help="Cloud accelerator (Modal default A10, Colab default T4)",
    )
    return parser


def resolve_cli_backend(
    requested: Optional[str],
    contract_backend: Optional[str],
    backend_locked: bool,
    is_smoke_run: bool,
) -> str:
    """Resolve the effective execution backend for the runner CLI.

    Explicit ``--backend`` wins; otherwise the task contract's declared
    backend applies; otherwise local. Implicit smoke/probe runs default to local;
    the CLI separately rejects explicit cloud sample probes before dispatch.
    A locked contract rejects a different backend for FULL runs
    (raises ValueError; the CLI translates that into a parser error).
    """
    for backend in (requested, contract_backend):
        if backend is not None and (not isinstance(backend, str) or backend.strip().lower() not in {"local", "modal", "kaggle", "colab"}):
            raise ValueError(f"Unknown execution backend: {backend!r}")
    contract_backend = contract_backend.strip().lower() if contract_backend is not None else None
    if requested is None:
        if is_smoke_run:
            return "local"
        return (contract_backend or "local").strip().lower()
    requested = requested.strip().lower()
    if (
        backend_locked
        and contract_backend
        and requested != contract_backend
        and not is_smoke_run
    ):
        raise ValueError(
            f"Backend lock violation: the task contract locks the execution "
            f"backend to '{contract_backend}' (execution.locked: true) but "
            f"'{requested}' was requested. Run 'ai-harness set-backend {requested} --unlock' "
            f"to update the contract backend, or drop the --backend flag "
            f"(the contract default applies)."
        )
    return requested


def is_local_only_run(args, cfg_doc: Optional[Dict[str, Any]] = None) -> bool:
    """Whether this CLI invocation is a sample probe that must stay local.

    ``--debug``, ``--fold``, ``--probe-samples``, or a ``validation.sample_limit``
    in the experiment config all make the run a sample probe. Probes must never
    dispatch to the cloud backend: CORRECTNESS_CONTRACT §3 (sample probes never
    enter the official solution tree or candidate pool) and AGENTS.md §2.4
    (smoke/probes always run locally) — regardless of the contract backend lock.
    """
    if bool(getattr(args, "debug", False)):
        return True
    fold = getattr(args, "fold", None)
    if fold is not None:
        complete = ((cfg_doc or {}).get("validation") or {}).get("complete_folds")
        if complete is None or set(map(str, complete)) != {str(fold)}:
            return True
    if getattr(args, "probe_samples", None):
        return True
    if cfg_doc:
        limit = (cfg_doc.get("validation") or {}).get("sample_limit")
        if limit:
            return True
        folds = (cfg_doc.get("data") or {}).get("folds")
        if folds is not None:
            validation = cfg_doc.get("validation") or {}
            required = validation.get("complete_folds")
            if required is None:
                required = list(range(int(validation.get("num_folds", 5))))
            if set(map(str, folds)) != set(map(str, required)):
                return True
    return False


def validate_cloud_probe_boundary(args, cfg_doc):
    """Only attached bounded Modal and Colab probes have selection-aware import."""
    if (getattr(args, 'backend', None) in {'modal', 'kaggle', 'colab'}
            and is_local_only_run(args, cfg_doc)):
        if getattr(args, 'backend', None) == 'kaggle':
            if not getattr(args, 'dry_run', False):
                raise ValueError('Cloud sample probes are not supported for Kaggle')
            return None
        if getattr(args, 'detach', False):
            raise ValueError('Remote probes require attached execution')
        from harness.cloud_probe import probe_selection
        return probe_selection(debug=getattr(args, 'debug', False), fold=getattr(args, 'fold', None),
                               probe_samples=getattr(args, 'probe_samples', None), config=cfg_doc)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for universal training runner."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.unbuffered:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(line_buffering=True, write_through=True)

    project = HarnessProject.discover(args.project_root, args.task_config)
    from harness.toolchain import ensure_pinned_toolchain

    _pinned = ensure_pinned_toolchain(project.root, "harness.runner", sys.argv[1:])
    if _pinned is not None:
        return int(_pinned.returncode)
    os.environ["HARNESS_PROJECT_ROOT"] = str(project.root)
    os.environ["HARNESS_TASK_CONFIG"] = str(project.task_config_path)
    if str(project.root) not in sys.path:
        sys.path.insert(0, str(project.root))
    os.chdir(project.root)

    def resolve_project_path(value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (project.root / path).resolve()

    config_path = resolve_project_path(args.config)
    if not config_path.is_file():
        parser.error(f"Experiment config does not exist: {config_path}")

    # Resolve and admit one effective model plan before choosing local or cloud
    # execution. Cloud dispatch receives this same merged mapping.
    effective_cfg = resolve_effective_config(project, config_path, args)
    task_spec = load_active_task_spec(project.task_config_path)
    model_plan = prepare_or_validate_model_plan(
        task_spec,
        effective_cfg,
        ModelStore(),
        project=project,
    )
    enforce_model_admission(model_plan)

    # Execution-backend contract: the task spec may declare a default backend
    # (task.execution.backend) and lock it (task.execution.locked). Enforcing
    # here — not only in the agent bridge — stops silent local training when
    # the runner CLI is invoked directly (agent terminal calls, scripts).
    contract_backend = getattr(task_spec, "execution_backend", None)
    backend_locked = bool(getattr(task_spec, "execution_locked", False))
    requested_backend = args.backend
    # Probe detection must see inherited validation.sample_limit too.
    cfg_doc: Optional[Dict[str, Any]] = effective_cfg
    scope_config = {**cfg_doc, "validation": {**task_spec.metadata.get("validation", {}), **cfg_doc.get("validation", {})}}
    is_smoke_run = is_local_only_run(args, scope_config)
    # Re-entrancy guard: when this process was started by a dispatched remote
    # kernel (Kaggle/Modal template sets AI_HARNESS_REMOTE_KERNEL=1), we ARE
    # the training environment. The task contract's cloud backend must not be
    # re-applied here — it would dispatch a nested kernel from inside the
    # kernel (and fail the upload-consent check, which only exists locally).
    inside_remote_kernel = os.environ.get("AI_HARNESS_REMOTE_KERNEL") == "1"
    try:
        args.backend = resolve_cli_backend(
            requested_backend, contract_backend, backend_locked, is_smoke_run
        )
    except ValueError as exc:
        parser.error(str(exc))
    if inside_remote_kernel:
        # Resolve and enforce the lock first. This flag only prevents recursion.
        args.backend = "local"
        print("[ai-harness] inside a dispatched remote kernel; executing without re-dispatch")
    if requested_backend is None and contract_backend and not is_smoke_run:
        print(
            f"[ai-harness] backend from task contract: {args.backend}"
            + (" (execution.locked: true)" if backend_locked else "")
        )
    elif (
        is_smoke_run and backend_locked and contract_backend
        and args.backend == "local" and not inside_remote_kernel
    ):
        print(
            f"[ai-harness] smoke run staying local despite backend lock "
            f"(contract backend: {contract_backend})"
        )

    try:
        remote_probe_spec = validate_cloud_probe_boundary(args, effective_cfg)
    except ValueError as exc:
        parser.error(str(exc))

    # Dispatch remote runs through the selected provider.
    if args.backend == "modal":
        from harness.cloud_runner import run_via_modal

        run_via_modal(
            config_path=str(config_path),
            project_root=project.root,
            job_id=getattr(args, "job_id", None),
            gpu=args.gpu or "A10",
            detach=getattr(args, "detach", False),
            dry_run=getattr(args, "dry_run", False),
            effective_config=effective_cfg,
            base_config=getattr(args, "base_config", None),
            probe_spec=remote_probe_spec,
        )
        return 0
    elif args.backend == "colab":
        from harness.colab_runner import run_via_colab

        run_via_colab(
            config_path=str(config_path), project_root=project.root,
            job_id=args.job_id, gpu=args.gpu, dry_run=args.dry_run, detach=args.detach,
            effective_config=effective_cfg, base_config=args.base_config, probe_spec=remote_probe_spec,
        )
        return 0
    elif args.backend == "kaggle":
        from harness.cloud_runner import run_via_kaggle

        run_via_kaggle(
            config_path=str(config_path),
            project_root=project.root,
            job_id=getattr(args, "job_id", None),
            force_import=getattr(args, "force_import", False),
            dry_run=getattr(args, "dry_run", False),
            effective_config=effective_cfg,
            base_config=getattr(args, "base_config", None),
        )
        return 0

    # Local execution consumes the same config already admitted above.
    cfg = effective_cfg

    exp_id = cfg.get("experiment", {}).get("id", config_path.stem)
    args.project_root = str(project.root)
    args.task_config = str(project.task_config_path)
    # Worker state belongs to dashboard job IDs (job_...). Remote dispatch
    # identities (e.g. kaggle_<exp>_<hex>) only bind the artifact run_id and
    # must not touch worker state.
    worker_job_id = None
    if args.job_id:
        from harness.job_state import JOB_ID_PATTERN

        if JOB_ID_PATTERN.fullmatch(str(args.job_id)):
            worker_job_id = str(args.job_id)
        else:
            print(
                f"[ai-harness] job-id '{args.job_id}' is not a dashboard worker "
                "job id; skipping worker state update"
            )
    try:
        runner = UniversalRunner(cfg=cfg, config_path=str(config_path), args=args)
        runner.run()
    except Exception as exc:
        if worker_job_id:
            from harness.job_state import update_worker_state

            update_worker_state(
                project.root,
                worker_job_id,
                status="FAILED",
                provider_status="FAILED",
                error_message=str(exc),
                exp_id=str(exp_id),
                config_sha256=__import__("hashlib")
                .sha256(config_path.read_bytes())
                .hexdigest(),
            )
        raise
    if worker_job_id:
        import json

        from harness.job_state import update_worker_state

        exp_dir = runner.exp_dir
        metrics_path = exp_dir / "metrics.json"
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.is_file()
            else {}
        )
        files = (
            sorted(path for path in exp_dir.iterdir() if path.is_file())
            if exp_dir.is_dir()
            else []
        )
        update_worker_state(
            project.root,
            worker_job_id,
            status="COMPLETED",
            provider_status="COMPLETED",
            result_metrics=metrics if isinstance(metrics, dict) else {"folds": metrics},
            artifact_paths=[
                path.relative_to(project.root).as_posix() for path in files
            ],
            exp_id=str(exp_id),
            config_sha256=__import__("hashlib")
            .sha256(config_path.read_bytes())
            .hexdigest(),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
