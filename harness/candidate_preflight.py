"""Preflight verification of candidate predictions before costly runs or submissions.

Enforces epistemic grounding:
- Computes Spearman rho and Pearson r against incumbent or baseline.
- Measures rank swaps and distribution of absolute probability/score deltas.
- Flags pseudo-orthogonal micro-tinkering (rho >= 0.995).
- Emits structured PreflightReceipt validated against JSON schema.
"""
from __future__ import annotations

import json
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from harness.artifacts import _fresh_sha256, digest, sha256
from harness.audit_gate import semantic_prediction_hash
from harness.io_utils import atomic_write_json
from harness.policy_schema import validate_document
from harness.project import HarnessProject

_PREFLIGHT_ID_PATTERN = re.compile(r"^preflight-[a-f0-9]{32}$")
_EVALUATION_ID_PATTERN = re.compile(r"^evaluation-[a-f0-9]{64}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_prediction_similarity(
    cand_preds: np.ndarray,
    inc_preds: np.ndarray,
) -> Dict[str, Any]:
    """Calculate rank correlation, linear correlation, and delta distribution."""
    cand = np.asarray(cand_preds, dtype=np.float64)
    inc = np.asarray(inc_preds, dtype=np.float64)

    if cand.shape != inc.shape or len(cand) == 0:
        raise ValueError(f"Shape mismatch or empty arrays: cand={cand.shape}, inc={inc.shape}")

    # Spearman rank correlation
    s_corr, _ = stats.spearmanr(cand, inc)
    if np.isnan(s_corr):
        # Constant array
        s_corr = 1.0 if np.allclose(cand, inc) else 0.0

    # Pearson correlation
    p_corr, _ = stats.pearsonr(cand, inc)
    if np.isnan(p_corr):
        p_corr = 1.0 if np.allclose(cand, inc) else 0.0

    diffs = np.abs(cand - inc)
    mean_delta = float(np.mean(diffs))
    max_delta = float(np.max(diffs))
    p95_delta = float(np.percentile(diffs, 95))

    # Fast estimate of rank swaps (discordant pairs)
    # Using sample or full rank comparison
    n = len(cand)
    rank_cand = stats.rankdata(cand)
    rank_inc = stats.rankdata(inc)
    # For performance on large arrays (e.g. 300k), estimate rank swap ratio via Kendall tau
    # Kendall tau = (concordant - discordant) / (n*(n-1)/2)
    # rank_swap_ratio = (1 - tau) / 2
    if n > 5000:
        # Sample for speed on very large arrays
        sub_idx = np.random.RandomState(42).choice(n, size=5000, replace=False)
        tau, _ = stats.kendalltau(rank_cand[sub_idx], rank_inc[sub_idx])
    else:
        tau, _ = stats.kendalltau(rank_cand, rank_inc)

    if np.isnan(tau):
        tau = 1.0 if np.allclose(cand, inc) else 0.0

    swap_ratio = float(np.clip((1.0 - tau) / 2.0, 0.0, 1.0))
    # Estimated total discordant pairs
    total_pairs = (n * (n - 1)) // 2
    swap_count = int(round(swap_ratio * total_pairs))

    return {
        "spearman_rho": float(s_corr),
        "pearson_r": float(p_corr),
        "mean_abs_delta": mean_delta,
        "max_abs_delta": max_delta,
        "p95_abs_delta": p95_delta,
        "rank_swap_count": swap_count,
        "rank_swap_ratio": swap_ratio,
    }


def resolve_incumbent_prediction(project: HarnessProject) -> Optional[Path]:
    """Auto-resolve the incumbent prediction file from control OOF or best submission."""
    # 1. Check control OOF
    ctrl_oof = project.artifacts_dir / "control" / "oof_predictions.csv"
    if ctrl_oof.is_file():
        return ctrl_oof

    # 2. Check submissions registry
    reg_path = project.artifacts_dir / "submissions" / "registry.json"
    if reg_path.is_file():
        try:
            records = json.loads(reg_path.read_text(encoding="utf-8")).get("submissions", [])
            scored = [r for r in records if r.get("status") in {"SCORED", "SUBMITTED"} and r.get("candidate_path")]
            if scored:
                # Return the highest scored or latest
                return Path(scored[-1]["candidate_path"])
        except Exception:
            pass

    return None


def _citation_dependencies_for_config(config: Dict[str, Any], claim_out: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    research = config.get("research") or {}
    grounding = config.get("grounding") or {}
    values = list(config.get("citation_dependencies") or [])
    values.extend(research.get("citation_dependencies") or [])
    values.extend(grounding.get("citation_dependencies") or [])
    values.extend(grounding.get("audit_receipts") or [])
    if grounding.get("source_type") == "kaggle_discussion" and not values:
        values.append("__AI_HARNESS_DISCUSSION_RECEIPT_REQUIRED__")
    if claim_out is not None:
        claim_out.extend(config.get("citation_claims") or [])
        claim_out.extend(research.get("citation_claims") or [])
        claim_out.extend(grounding.get("citation_claims") or [])
    return list(dict.fromkeys(values))


def _citation_dependencies_from_lineage(project: HarnessProject, prediction_path: Path,
                                        claim_out: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """Recover citation dependencies from a sealed run or candidate lineage."""
    artifacts = project.artifacts_dir.resolve()
    try:
        prediction_path.resolve().relative_to(artifacts)
    except ValueError:
        return []

    folder = prediction_path.resolve().parent
    while folder != artifacts and folder.is_relative_to(artifacts):
        candidate_manifest_path = folder / "candidate_manifest.json"
        if candidate_manifest_path.is_file():
            manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8-sig"))
            from harness.candidates import validate_candidate
            validate_candidate(project, manifest)
            configs = [project.artifacts_dir / source_id / "run_config.yaml"
                       for source_id in manifest.get("source_ids", [])]
            return _dependencies_from_config_paths(configs, claim_out)
        if (folder / "artifact_manifest.json").is_file() and (folder / "run_config.yaml").is_file():
            from harness.artifacts import validate_run
            from harness.plugins import TaskPluginContext, load_task_plugin
            from harness.task_spec import load_active_task_spec
            task_spec = load_active_task_spec(project.task_config_path)
            context = TaskPluginContext(project.root, project.task_config_path, task_spec, project.plugin_id or "default")
            plugin = load_task_plugin(project.plugin_id, context)
            validate_run(folder, task_spec, plugin=plugin, project_root=project.root)
            return _dependencies_from_config_paths([folder / "run_config.yaml"], claim_out)
        folder = folder.parent
    raise ValueError("CITATION_LINEAGE_UNRESOLVED: prediction file is under artifacts but has no sealed run/candidate manifest")


def _dependencies_from_config_paths(paths: List[Path], claim_out: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    import yaml

    dependencies = []
    for path in paths:
        if not path.is_file():
            raise ValueError(f"CITATION_LINEAGE_CONFIG_MISSING: {path}")
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
        dependencies.extend(_citation_dependencies_for_config(config, claim_out))
    return list(dict.fromkeys(dependencies))


def _source_model_manifest(project: HarnessProject, exp_id: str, spec: Any) -> Dict[str, Any]:
    """Load one source run's sealed model records for candidate binding."""
    from harness.artifacts import validate_run

    run_dir = project.artifacts_dir / exp_id
    context = None
    plugin = None
    from harness.plugins import TaskPluginContext, load_task_plugin

    context = TaskPluginContext(
        project.root, project.task_config_path, spec, project.plugin_id or "default"
    )
    plugin = load_task_plugin(project.plugin_id, context)
    manifest = validate_run(run_dir, task_spec=spec, plugin=plugin, expected={"exp_id": exp_id},
                            project_root=project.root)
    source = dict(manifest)
    manifest_path = run_dir / "artifact_manifest.json"
    source["source_manifest_digest"] = sha256(manifest_path)
    source["exp_id"] = exp_id
    lock_path = run_dir / "model_lock.json"
    if lock_path.is_file():
        source["model_lock"] = json.loads(lock_path.read_text(encoding="utf-8"))
        source["model_lock_path"] = str(lock_path)
    receipt_path = run_dir / "model_policy_receipt.json"
    if receipt_path.is_file():
        source["model_policy_receipt"] = json.loads(receipt_path.read_text(encoding="utf-8"))
        source["model_policy_receipt_path"] = str(receipt_path)
    return source


def _preflight_model_binding(
    project: HarnessProject,
    candidate_path: Path,
    candidate_frame: pd.DataFrame,
    *,
    source_exp_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve the candidate subject and current model-policy assessment."""
    from harness.model_assets.lineage import (
        CandidateSubject,
        evaluate_candidate_model_policy,
        model_policy_digest,
        resolve_candidate_model_closure,
        semantic_candidate_prediction_hash,
    )
    from harness.task_spec import load_active_task_spec

    spec = load_active_task_spec(project.task_config_path)
    task_id = str(spec.metadata.get("id") or spec.metadata.get("name") or "task")
    policy = spec.competition_rules
    policy_digest = model_policy_digest(policy, spec.model_governance_config)
    try:
        semantic_hash = semantic_candidate_prediction_hash(candidate_frame, spec)
    except (TypeError, ValueError):
        import hashlib

        semantic_hash = hashlib.sha256(
            candidate_frame.to_csv(index=False).encode("utf-8")
        ).hexdigest()
    governance_required = str(spec.model_governance_config.get("mode", "legacy")).lower() == "required"

    candidate_manifest_path = None
    run_id = source_exp_id
    if run_id is None:
        try:
            candidate_path.resolve().relative_to(project.artifacts_dir.resolve())
        except ValueError:
            pass
        else:
            folder = candidate_path.resolve().parent
            while folder != project.artifacts_dir and folder.is_relative_to(project.artifacts_dir):
                if (folder / "candidate_manifest.json").is_file():
                    candidate_manifest_path = folder / "candidate_manifest.json"
                    break
                if (folder / "artifact_manifest.json").is_file() and (folder / "run_config.yaml").is_file():
                    run_id = folder.name
                    break
                folder = folder.parent

    if run_id and (project.artifacts_dir / run_id / "candidate_manifest.json").is_file():
        candidate_manifest_path = project.artifacts_dir / run_id / "candidate_manifest.json"
        run_id = None

    if candidate_manifest_path is not None:
        from harness.candidates import validate_candidate

        candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
        validate_candidate(project, candidate_manifest)
        recipe = {
            "mode": candidate_manifest.get("mode"),
            "source_ids": list(candidate_manifest.get("source_ids") or []),
            "details": candidate_manifest.get("details") or {},
        }
        source_manifests = [
            _source_model_manifest(project, exp_id, spec)
            for exp_id in recipe["source_ids"]
        ]
    elif run_id:
        recipe = {"mode": "run", "source_ids": [run_id]}
        source_manifests = [_source_model_manifest(project, run_id, spec)]
    else:
        recipe = {"mode": "unbound_prediction_file", "source_ids": []}
        source_manifests = []

    closure = resolve_candidate_model_closure(source_manifests, recipe)
    closure.governance_required = closure.governance_required or governance_required
    assessment = evaluate_candidate_model_policy(closure, policy)
    subject = CandidateSubject(
        task_id=task_id,
        recipe=recipe,
        source_manifest_digests=closure.source_manifest_digests,
        model_lock_digests=closure.model_lock_digests,
        semantic_prediction_hash=semantic_hash,
        model_policy_digest=policy_digest,
        model_lineage_digest=closure.model_lineage_digest,
    )
    return {
        "candidate_subject_digest": subject.candidate_subject_digest,
        "candidate_subject": subject.to_dict(),
        "model_lock_digest": closure.model_lock_digest,
        "model_policy_digest": policy_digest,
        "model_lineage_digest": closure.model_lineage_digest,
        "model_compliance_status": assessment.status,
        "model_compliance_eligible": assessment.eligible,
        "model_compliance_reasons": list(assessment.reasons),
        "governance_required": closure.governance_required,
    }


def run_candidate_preflight(
    project_root: str | Path,
    candidate_path: str | Path,
    incumbent_path: Optional[str | Path] = None,
    id_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    citation_dependencies: Optional[List[str]] = None,
    source_exp_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Perform preflight analysis comparing candidate predictions to an incumbent baseline."""
    if not candidate_path:
        raise ValueError("candidate_path is required for candidate preflight verification.")
    project = HarnessProject.discover(Path(project_root).resolve())
    cand_p = Path(candidate_path)
    if not cand_p.is_absolute():
        cand_p = (project.root / cand_p).resolve()

    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidate prediction file not found: {cand_p}")

    inc_p = Path(incumbent_path) if incumbent_path else resolve_incumbent_prediction(project)
    if inc_p and not inc_p.is_absolute():
        inc_p = (project.root / inc_p).resolve()

    if not inc_p or not inc_p.is_file():
        raise FileNotFoundError(
            f"Incumbent prediction file could not be resolved (target: {inc_p}). "
            "Please provide an explicit incumbent_path."
        )

    from harness.task_spec import load_active_task_spec
    spec = load_active_task_spec(project.task_config_path)
    text_task = bool(spec.subtasks) and all(
        st.task_type in {"speech_recognition", "text_generation"} for st in spec.subtasks.values()
    )
    interactive = any(st.task_type == "interactive_agent" for st in spec.subtasks.values())
    if interactive and len(spec.subtasks) != 1:
        raise ValueError("Interactive preflight requires a single declared output")
    # Preserve IDs and transcripts such as "001" and "NA".
    csv_options = dict(dtype=str, keep_default_na=False) if text_task or interactive else {}
    df_cand = pd.read_csv(cand_p, **csv_options)
    df_inc = pd.read_csv(inc_p, **csv_options)

    # Determine ID column
    resolved_id_col = id_col
    if not resolved_id_col:
        for col in (spec.id_column, "id", "ID", "Id", "row_id", "sample_id"):
            if col in df_cand.columns and col in df_inc.columns:
                resolved_id_col = col
                break

    if resolved_id_col:
        for frame in (df_cand, df_inc):
            if resolved_id_col not in frame:
                raise ValueError(f"Missing prediction ID column: {resolved_id_col}")
            if frame[resolved_id_col].isna().any() or frame[resolved_id_col].eq("").any():
                raise ValueError("Prediction IDs must be non-null")
        if df_cand[resolved_id_col].duplicated().any():
            raise ValueError(f"Duplicate IDs detected in candidate predictions column '{resolved_id_col}'")
        if df_inc[resolved_id_col].duplicated().any():
            raise ValueError(f"Duplicate IDs detected in incumbent predictions column '{resolved_id_col}'")

        cand_ids = set(df_cand[resolved_id_col])
        inc_ids = set(df_inc[resolved_id_col])
        if cand_ids != inc_ids:
            missing = len(inc_ids - cand_ids)
            extra = len(cand_ids - inc_ids)
            raise ValueError(
                f"Candidate and incumbent ID sets do not match: missing {missing}, extra {extra}"
            )

        df_cand = df_cand.sort_values(resolved_id_col).reset_index(drop=True)
        df_inc = df_inc.sort_values(resolved_id_col).reset_index(drop=True)

    if len(df_cand) != len(df_inc):
        raise ValueError(f"Row count mismatch after alignment: cand={len(df_cand)}, inc={len(df_inc)}")

    # Determine Prediction column
    resolved_pred_col = pred_col
    if (text_task or interactive) and not resolved_pred_col:
        if len(spec.subtasks) != 1:
            raise ValueError("Specify pred_col for a multi-output text task")
        key, sub = next(iter(spec.subtasks.items()))
        def text_column(frame):
            choices = (f"pred_{key}", key, sub.column, "prediction", "pred")
            match = next((c for c in choices if c in frame and c != resolved_id_col), None)
            if not match:
                raise ValueError("Specify pred_col for this prediction file")
            return match
        resolved_pred_col, inc_pred_col = text_column(df_cand), text_column(df_inc)
    elif not resolved_pred_col:
        cand_cols = [c for c in df_cand.columns if c != resolved_id_col]
        inc_cols = [c for c in df_inc.columns if c != resolved_id_col]
        if len(cand_cols) == 1 and len(inc_cols) == 1:
            resolved_pred_col = cand_cols[0]
            inc_pred_col = inc_cols[0]
        else:
            for c in ("satisfaction", "target", "label", "pred", "prediction", "probability"):
                if c in cand_cols and c in inc_cols:
                    resolved_pred_col = c
                    inc_pred_col = c
                    break
            if not resolved_pred_col:
                resolved_pred_col = cand_cols[0]
                inc_pred_col = inc_cols[0]
    else:
        inc_pred_col = resolved_pred_col

    if interactive:
        from harness.structured_predictions import canonical_episode

        if not resolved_id_col or df_cand.empty:
            raise ValueError("Interactive preflight requires nonempty, ID-aligned predictions")
        for frame, column in ((df_cand, resolved_pred_col), (df_inc, inc_pred_col)):
            if column == resolved_id_col or column not in frame:
                raise ValueError("Missing or invalid interactive prediction column")
            if frame[resolved_id_col].str.strip().eq("").any():
                raise ValueError("Prediction IDs must be non-blank")
        left = df_cand[resolved_pred_col].map(canonical_episode)
        right = df_inc[inc_pred_col].map(canonical_episode)
        changed = int((left != right).sum())
        disagreement = changed / len(left)
        similarity = dict(method="structured_json", disagreement=disagreement, changed_rows=changed)
    elif text_task:
        if not resolved_id_col or df_cand.empty:
            raise ValueError("Text preflight requires nonempty, ID-aligned predictions")
        floor = float((spec.submission_spec or {}).get("min_diff_pct", 2)) / 100
        if not 0 <= floor <= 1:
            raise ValueError("Invalid text disagreement floor")
        disagreement = float((df_cand[resolved_pred_col] != df_inc[inc_pred_col]).mean())
        similarity = dict(method="exact_disagreement", disagreement=disagreement, minimum_disagreement=floor)
    else:
        y_cand = df_cand[resolved_pred_col].to_numpy(dtype=np.float64)
        y_inc = df_inc[inc_pred_col].to_numpy(dtype=np.float64)
        similarity = compute_prediction_similarity(y_cand, y_inc)
        rho = similarity["spearman_rho"]

    # Epistemic classification
    if interactive:
        classification = "STRUCTURED_OUTPUT"
        verdict = "REQUIRES_PAIRED_GAIN" if changed else "FLAGGED_NEAR_DUPLICATE"
        delusion_warning = "JSON differences alone cannot establish behavioral diversity."
        recommendation = f"Structured outputs differ on {changed}/{len(left)} rows. Verify paired OOF gain before pitching."
    elif text_task:
        flagged = disagreement == 0 or disagreement < floor
        classification = "SIMILAR_TEXT" if flagged else "DIVERSE_CANDIDATE"
        verdict = "FLAGGED_NEAR_DUPLICATE" if flagged else "PASS"
        delusion_warning = "Similar text predictions require verified paired OOF gain." if flagged else None
        recommendation = f"Text predictions differ on {disagreement:.2%} of aligned rows."
    elif rho >= 0.999:
        classification = "TRIVIAL_PERTURBATION"
        verdict = "FLAGGED_NEAR_DUPLICATE"
        delusion_warning = (
            f"CRITICAL DELUSION WARNING: Spearman rho = {rho:.6f} (>= 0.999). "
            "This candidate is nearly identical in rank ordering to the incumbent. "
            "Rank similarity alone does not establish why any score changed; require verified paired OOF gain "
            "before pitching it for submission."
        )
        recommendation = (
            "Do not pitch this candidate for submission without a verified paired OOF evaluation showing gain. "
            "Otherwise explore an orthogonal, predeclared research mechanism."
        )
    elif rho >= 0.995:
        classification = "MINOR_REWEIGHTING"
        verdict = "FLAGGED_NEAR_DUPLICATE"
        delusion_warning = (
            f"WARNING: Spearman rho = {rho:.6f} (>= 0.995). "
            "Candidate exhibits very high rank correlation with incumbent. "
            "Only submit if an independent, predeclared paired metric decision rule establishes verified gain."
        )
        recommendation = (
            "CAUTION: Preflight flagged near-duplicate. Requires verified paired OOF gain before submission."
        )
    else:
        classification = "DIVERSE_CANDIDATE"
        verdict = "PASS"
        delusion_warning = None
        recommendation = (
            f"PASS: Candidate exhibits healthy behavioral diversity (Spearman rho = {rho:.4f}, "
            f"rank swap ratio = {similarity['rank_swap_ratio']:.2%})."
        )

    try:
        sem_cand = semantic_prediction_hash(df_cand, spec)
        sem_inc = semantic_prediction_hash(df_inc, spec)
    except Exception:
        import hashlib
        sem_cand = hashlib.sha256(df_cand.to_csv(index=False).encode("utf-8")).hexdigest()
        sem_inc = hashlib.sha256(df_inc.to_csv(index=False).encode("utf-8")).hexdigest()

    lineage_claims: List[Dict[str, Any]] = []
    derived_dependencies = _citation_dependencies_from_lineage(project, cand_p, lineage_claims)
    dependencies = list(dict.fromkeys([*derived_dependencies, *(citation_dependencies or [])]))
    model_binding = _preflight_model_binding(
        project, cand_p, df_cand, source_exp_id=source_exp_id
    )
    from harness.citation_audit import enforce_citation_admission
    citation_admission = enforce_citation_admission(
        project.root, {"citation_dependencies": dependencies, "citation_claims": lineage_claims}, action="candidate_preflight")
    receipt = {
        "schema_version": 3,
        "preflight_id": "preflight-" + uuid.uuid4().hex,
        "candidate": {
            "path": str(cand_p),
            "sha256": _fresh_sha256(cand_p),
            "semantic_hash": sem_cand,
            "row_count": len(df_cand),
        },
        "incumbent": {
            "path": str(inc_p),
            "sha256": _fresh_sha256(inc_p),
            "semantic_hash": sem_inc,
            "row_count": len(df_inc),
        },
        "similarity": similarity,
        "classification": classification,
        "delusion_warning": delusion_warning,
        "recommendation": recommendation,
        "verdict": verdict,
        "citation_dependencies": dependencies,
        "citation_claims": lineage_claims,
        "citation_admission": citation_admission,
        "candidate_subject_digest": model_binding["candidate_subject_digest"],
        "model_lock_digest": model_binding["model_lock_digest"],
        "model_policy_digest": model_binding["model_policy_digest"],
        "model_lineage_digest": model_binding["model_lineage_digest"],
        "model_compliance_status": model_binding["model_compliance_status"],
        "created_at": _utc_now_iso(),
    }
    receipt["receipt_digest"] = digest(receipt)

    validate_document("candidate_preflight_receipt", receipt, version=3)

    # Persist receipt
    out_dir = project.root / ".ai-harness" / "artifacts" / "preflight"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{receipt['preflight_id']}.json"
    atomic_write_json(out_path, receipt)

    return receipt


def load_preflight_receipt(project_root: str | Path, preflight_id: str) -> Optional[Dict[str, Any]]:
    """Load a schema-validated candidate preflight receipt by its exact ID."""
    if not isinstance(preflight_id, str) or not _PREFLIGHT_ID_PATTERN.fullmatch(preflight_id):
        return None
    path = Path(project_root).resolve() / ".ai-harness" / "artifacts" / "preflight" / f"{preflight_id}.json"
    if not path.is_file():
        return None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    validate_document("candidate_preflight_receipt", receipt, version=receipt.get("schema_version", 1))
    if receipt.get("preflight_id") != preflight_id:
        raise ValueError("Preflight receipt ID does not match its requested ID.")
    if receipt.get("schema_version") in {2, 3}:
        unsigned = dict(receipt)
        receipt_digest = unsigned.pop("receipt_digest", None)
        if receipt_digest != digest(unsigned):
            raise ValueError("Preflight receipt digest mismatch.")
    return receipt


def _prediction_source(file_record, run):
    """Match exact bytes to a sealed prediction or a reproducible plugin submission."""
    files = run["manifest"]["files"]
    if files.get("oof_predictions.csv") == file_record["sha256"]:
        return "oof"
    if ("test_predictions.csv" not in files
            or run["manifest"].get("prediction_splits", {}).get("test_predictions.csv") != "test"):
        return None
    if files["test_predictions.csv"] == file_record["sha256"]:
        return "test"
    with tempfile.TemporaryDirectory(prefix="aih-pitch-") as tmp:
        output = Path(tmp) / Path(file_record["path"]).name
        predictions = pd.read_csv(run["directory"] / "test_predictions.csv")
        path = run["plugin"].build_submission(run["context"], predictions, output) or output
        run["plugin"].validate_submission(run["context"], path)
        return "test" if _fresh_sha256(path) == file_record["sha256"] else None


def validate_incumbent_file(root, receipt):
    record = receipt["incumbent"]
    path = (Path(root) / record["path"]).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file() or _fresh_sha256(path) != record["sha256"]:
        raise ValueError("Incumbent file missing or hash differs from preflight. Rerun candidate_preflight.")


def _validate_paired_oof_gain(
    project: HarnessProject,
    evaluation_id: Optional[str],
    candidate_exp_id: Optional[str],
    incumbent_exp_id: Optional[str],
    preflight: Dict[str, Any],
) -> tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """Verify an indexed machine evaluation for the cited candidate/control pair."""
    if not evaluation_id:
        return False, None, "Provide paired_oof_evaluation_id for machine-verified paired OOF gain."
    if not _EVALUATION_ID_PATTERN.fullmatch(str(evaluation_id)):
        return False, None, "paired_oof_evaluation_id is malformed."
    if not candidate_exp_id or not incumbent_exp_id:
        return False, None, "Provide candidate_exp_id and incumbent_exp_id to bind the paired evaluation."

    from harness.decision_rules import verified_gain_evidence

    try:
        receipt, runs = verified_gain_evidence(project, evaluation_id)
        for role, exp_id in (("candidate", candidate_exp_id), ("control", incumbent_exp_id)):
            if receipt[role]["id"] != exp_id or receipt[role]["partition"] != "oof":
                return False, None, "Evaluation must match the specified candidate and incumbent OOF runs."
        candidate_kind = _prediction_source(preflight["candidate"], runs["candidate"])
        control_kind = _prediction_source(preflight["incumbent"], runs["control"])
        if not candidate_kind or candidate_kind != control_kind:
            return False, None, "Preflight files must match the evaluated runs on the same prediction split."
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return False, None, f"Could not verify the paired OOF evaluation: {exc}"
    return True, receipt, None


def validate_candidate_pitch(
    project_root: str | Path,
    preflight_id: str,
    candidate_path: Optional[str | Path] = None,
    *,
    claim_kind: str = "submission_candidate",
    candidate_exp_id: Optional[str] = None,
    incumbent_exp_id: Optional[str] = None,
    paired_oof_evaluation_id: Optional[str] = None,
    citation_dependencies: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Validate a cited preflight and block near-duplicate pitches without paired OOF gain."""
    project = HarnessProject.discover(Path(project_root).resolve())
    errors: List[str] = []
    warnings: List[str] = []
    citation_bundle: Dict[str, Any] = {"preflight_id": preflight_id}
    citation_admission = {"status": "not_applicable", "admission": "not_applicable",
                          "reason": "NO_EXTERNAL_CITATION_DEPENDENCIES", "receipt_digests": []}
    allowed_claim_kinds = {"blend", "temperature_tuning", "submission_candidate", "candidate"}
    if claim_kind not in allowed_claim_kinds:
        errors.append(f"claim_kind must be one of {', '.join(sorted(allowed_claim_kinds))}.")

    if not isinstance(preflight_id, str) or not _PREFLIGHT_ID_PATTERN.fullmatch(preflight_id):
        receipt = None
        errors.append("preflight_id is malformed; cite an ID returned by candidate_preflight.")
    else:
        try:
            receipt = load_preflight_receipt(project.root, preflight_id)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            receipt = None
            errors.append(f"Preflight receipt is invalid: {exc}")
        if receipt is None and not errors:
            errors.append("preflight_id was not found in this workspace; run candidate_preflight first.")

    evaluation = None
    if receipt is not None:
        from harness.citation_audit import enforce_citation_admission
        dependencies = list(receipt.get("citation_dependencies", []))
        dependencies.extend(citation_dependencies or [])
        dependencies = list(dict.fromkeys(dependencies))
        citation_admission = enforce_citation_admission(
            project.root, {"citation_dependencies": dependencies,
                           "citation_claims": receipt.get("citation_claims", [])}, action="candidate_pitch")
        if citation_admission.get("admission") not in {"allowed", "not_applicable"}:
            errors.append(f"Citation admission is {citation_admission.get('admission')}: {citation_admission.get('reason')}")
        try:
            validate_incumbent_file(project.root, receipt)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
        requested_path = candidate_path or receipt["candidate"]["path"]
        prediction_path = Path(requested_path)
        if not prediction_path.is_absolute():
            prediction_path = project.root / prediction_path
        prediction_path = prediction_path.resolve()
        inside_workspace = True
        try:
            prediction_path.relative_to(project.root)
        except ValueError:
            inside_workspace = False
            errors.append("Candidate pitch validation is limited to files inside the active workspace.")
        if inside_workspace and not prediction_path.is_file():
            errors.append(f"Candidate prediction file does not exist: {prediction_path}")
        elif inside_workspace and _fresh_sha256(prediction_path) != receipt["candidate"]["sha256"]:
            errors.append("Candidate prediction hash differs from the cited preflight receipt; rerun candidate_preflight.")
        if inside_workspace and prediction_path.is_file():
            try:
                lineage_claims: List[Dict[str, Any]] = []
                dependencies.extend(_citation_dependencies_from_lineage(project, prediction_path, lineage_claims))
                dependencies = list(dict.fromkeys(dependencies))
                combined_claims = [*receipt.get("citation_claims", []), *lineage_claims]
                unique_claims = {(item.get("claim_id"), item.get("claim_text")): item
                                 for item in combined_claims if isinstance(item, dict)}
                citation_admission = enforce_citation_admission(
                    project.root, {"citation_dependencies": dependencies,
                                   "citation_claims": list(unique_claims.values())}, action="candidate_pitch")
                if citation_admission.get("admission") not in {"allowed", "not_applicable"}:
                    errors.append(f"Citation admission is {citation_admission.get('admission')}: {citation_admission.get('reason')}")
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"Could not revalidate candidate citation lineage: {exc}")

        similarity = receipt.get("similarity") or {}
        rho = similarity.get("spearman_rho")
        requires_gain = (
            receipt.get("verdict") != "PASS"
            or isinstance(rho, (int, float)) and rho >= 0.995
        )
        if requires_gain and not errors:
            description = f"Spearman rho={rho}" if rho is not None else "text disagreement below threshold"
            if similarity.get("method") == "structured_json":
                warnings.append("Structured output comparison requires verified paired OOF gain.")
            else:
                warnings.append(
                    f"Near duplicate ({description}). Similarity alone does not establish score cause. "
                    "A verified paired OOF gain is required before this pitch is allowed."
                )
            verified, evaluation, reason = _validate_paired_oof_gain(
                project,
                paired_oof_evaluation_id,
                candidate_exp_id,
                incumbent_exp_id,
                receipt,
            )
            if verified:
                citation_bundle["paired_oof_evaluation_id"] = paired_oof_evaluation_id
                citation_bundle["candidate_exp_id"] = candidate_exp_id
                citation_bundle["incumbent_exp_id"] = incumbent_exp_id
                warnings.append("The cited paired OOF evaluation verifies positive gain for this candidate/control pair.")
            else:
                warnings.append(reason or "Paired OOF gain could not be verified.")

    citation_valid = receipt is not None and not errors
    is_flagged = bool(receipt) and (
        receipt.get("verdict") != "PASS"
        or (receipt.get("similarity") or {}).get("spearman_rho", 0) >= 0.995
    )
    paired_gain_verified = evaluation is not None
    allowed = citation_valid and (not is_flagged or paired_gain_verified)
    result = {
        "preflight_id": preflight_id,
        "claim_kind": claim_kind,
        "citation_valid": citation_valid,
        "citation_admission": citation_admission,
        "allowed": allowed,
        "verdict": receipt.get("verdict") if receipt else "INVALID_CITATION",
        "spearman_rho": (receipt.get("similarity") or {}).get("spearman_rho") if receipt else None,
        "errors": errors,
        "warnings": warnings,
        "citation_bundle": citation_bundle if allowed else None,
    }
    if receipt is not None:
        result["receipt"] = receipt
    if evaluation is not None:
        result["paired_oof_evaluation"] = evaluation
    return result
