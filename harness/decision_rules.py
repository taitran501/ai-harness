"""Prospective, evidence-bound promotion rules and paired metric uncertainty.

State is kept beside sealed runs. Scores supplied by callers, free-text lessons,
and public leaderboard notes are never substituted for recomputed evidence.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import Lock

import numpy as np
import pandas as pd
import yaml

from harness.artifacts import digest, sha256, validate_run
from harness.evaluation import metric_name
from harness.io_utils import atomic_write_json
from harness.paired_f1 import F1_METRICS, PreparedF1
from harness.intervention import (
    assess_intervention, changed_settings, enforce_intervention, intervention_contract, normalized_execution,
)
from harness.policy_schema import validate_document
from harness.state_store import transaction, workspace_lock

_EVALUATION_CACHE = OrderedDict()
_EVALUATION_CACHE_LOCK = Lock()
_CACHE_LIMIT = 128


def _evaluation_key(receipt):
    """Keep the persisted v1 index compatible across harness versions."""
    return digest({k: receipt[k] for k in ("rule_sha256", "policy_sha256", "evidence_sha256", "candidate", "preregistered")})


def _cache_key(directory, receipt):
    return (directory.resolve(), _evaluation_key(receipt), receipt["rule_id"], digest(receipt["comparison_slot"]))


def _cached_evaluation(project, receipt):
    """Reuse process-local computations only while the indexed receipt is intact."""
    directory = policy_directory(project)
    key = _cache_key(directory, receipt)
    with _EVALUATION_CACHE_LOCK:
        cached = _EVALUATION_CACHE.get(key)
        if cached is None:
            return None
        _EVALUATION_CACHE.move_to_end(key)
    index = json.loads((directory / "evaluations.json").read_text(encoding="utf-8"))
    if index["evaluations"].get(_evaluation_key(receipt)) != cached["evaluation_id"]:
        return None
    stored = read_decision_evaluation(directory / (cached["evaluation_id"] + ".json"))
    if stored != cached:
        raise ValueError("DECISION_EVALUATION_INTEGRITY: cached receipt changed")
    return DecisionEvaluationV1(copy.deepcopy(cached))


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class DecisionRuleNotSatisfied(ValueError):
    def __init__(self, reason_codes):
        self.reason_codes = list(reason_codes)
        super().__init__("Decision rule not satisfied: " + ", ".join(self.reason_codes))


class EvidenceNotComparable(DecisionRuleNotSatisfied):
    pass


@dataclass(frozen=True)
class MinimumEffect:
    value: float
    scale: str = "absolute"


@dataclass(frozen=True)
class MetricSelector:
    scope: str
    subtask_id: str | None
    name: str


@dataclass(frozen=True)
class EvidenceRef:
    kind: str
    id: str
    partition: str


@dataclass(frozen=True)
class UncertaintySpec:
    method: str
    unit: str
    unit_column: str | None
    stratify_column: str | None
    confidence_level: float
    resamples: int
    seed: int


@dataclass(frozen=True)
class DecisionRuleV1:
    schema_version: int
    kind: str
    metric: dict
    direction: str
    control: dict
    minimum_effect: dict
    comparator: str
    score_target: dict | None
    evidence_requirements: dict
    uncertainty: dict
    multiplicity: dict

    def __post_init__(self):
        validate_document("decision_rule", asdict(self))

    @classmethod
    def from_dict(cls, value):
        value = copy.deepcopy(value)
        value["metric"]["name"] = metric_name(value["metric"]["name"])
        return cls(**value)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class ResearchPolicy:
    schema_version: int = 1
    policy_id: str = "resolved-default-v1"
    minimum_effect: dict | None = None
    confidence_level: float = .95
    max_comparisons: int = 20
    bootstrap_resamples: int = 10000
    seed: int = 42
    max_spearman: float = .995
    stagnation_patience: int = 3
    near_duplicate_policy: str = "require_independent_promotion"
    require_confirmation_for_adaptive_search: bool = True

    def __post_init__(self):
        validate_document("research_policy", asdict(self))

    def to_dict(self):
        return asdict(self)


class DecisionEvaluationV1(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    def to_dict(self):
        return dict(self)


def read_decision_evaluation(path):
    """Sidecar integrity is checked before any projection or cache can use it."""
    value = json.loads(path.read_text(encoding="utf-8"))
    validate_document("decision_evaluation", value)
    expected_id = "evaluation-" + digest({k: v for k, v in value.items() if k != "evaluation_id"})
    if value["evaluation_id"] != expected_id or path.stem != expected_id:
        raise ValueError("DECISION_EVALUATION_INTEGRITY: receipt content changed")
    return value


def _metadata(spec):
    return spec.get("task", spec.get("metadata", spec)) if isinstance(spec, dict) else spec.metadata


def _project(project):
    from harness.project import HarnessProject
    return project if isinstance(project, HarnessProject) else HarnessProject.discover(project)


def resolve_research_policy(project, task_spec, session_budget=None):
    project = _project(project)
    metadata = _metadata(task_spec)
    sub = getattr(task_spec, "submission_spec", None) or metadata.get("submission_spec", {})
    sidecar = project.root / ".ai-harness/policies/research_policy.json"
    policy_data = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else sub.get("audit_policy", {})
    if sidecar.exists():
        validate_document("research_policy", policy_data)
    policy = ResearchPolicy(**policy_data)
    if policy.minimum_effect is None:
        explicit = None
        for source in (session_budget or {}, sub, metadata, metadata.get("evaluation_protocol", {})):
            for key in ("min_meaningful_improvement", "minimum_meaningful_improvement"):
                if source.get(key) is not None:
                    explicit = float(source[key])
                    if explicit == 0:
                        # Historical session defaults used zero for "unspecified".
                        # This is not a positive promotion rule and cannot verify support.
                        explicit = None
                        continue
                    break
            if explicit is not None:
                break
        normalized = {"accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1", "roc_auc", "pr_auc", "exact_match"}
        origin = "explicit_legacy_alias" if explicit is not None else "legacy_practical_default"
        if explicit is None and metric_name(metadata.get("primary_metric", "")) in normalized:
            explicit = .002
        if explicit is not None:
            policy = ResearchPolicy(**{**asdict(policy), "policy_id": origin, "minimum_effect": {"value": explicit, "scale": "absolute"}})
    return policy


def policy_directory(project):
    return _project(project).artifacts_dir / "policy_evidence"


def _rule(value):
    return value if isinstance(value, DecisionRuleV1) else DecisionRuleV1.from_dict(value)


def _validate_rule_policy(rule, policy, task_spec):
    selected = task_spec if rule.metric["scope"] == "primary" else task_spec.subtasks[rule.metric["subtask_id"]]
    if metric_name(selected.primary_metric) != rule.metric["name"] or selected.direction != rule.direction:
        raise EvidenceNotComparable(["IDENTITY_MISMATCH"])
    if rule.control["partition"] != rule.evidence_requirements["partition"]:
        raise EvidenceNotComparable(["IDENTITY_MISMATCH"])
    if policy.minimum_effect is None:
        # A predeclared explicit rule supplies the missing unit-bearing effect.
        pass
    elif (rule.minimum_effect["scale"] != policy.minimum_effect["scale"] or
          rule.minimum_effect["value"] < policy.minimum_effect["value"]):
        raise ValueError("Decision rule weakens minimum effect policy")
    if (rule.uncertainty["confidence_level"] < policy.confidence_level or
        rule.uncertainty["resamples"] < policy.bootstrap_resamples or
        rule.multiplicity["max_comparisons"] < policy.max_comparisons):
        raise ValueError("Decision rule weakens uncertainty policy")


def _confirmation_split(directory, task_spec, cfg):
    """Validate a single, task-declared holdout against its sealed execution plan."""
    contract = _metadata(task_spec).get("validation", {})
    strategy = task_spec.validation.strategy
    options = cfg.get("validation", {})
    if (contract.get("partition") != "confirmation" or strategy not in {"holdout", "external_holdout"}
            or options.get("strategy", strategy) != strategy
            or options.get("holdout_ratio", contract.get("holdout_ratio")) != contract.get("holdout_ratio")
            or options.get("dev_split_name", task_spec.validation.dev_split_name) != task_spec.validation.dev_split_name):
        raise EvidenceNotComparable(["CONFIRMATION_HOLDOUT_REQUIRED"])
    plan = json.loads((directory / "validation_partitions.json").read_text(encoding="utf-8"))
    declared, executed = plan["required_partitions"], plan["partitions"]
    if len(declared) != 1 or len(executed) != 1:
        raise EvidenceNotComparable(["CONFIRMATION_HOLDOUT_REQUIRED"])
    train, valid = executed[0].get("train_ids"), executed[0].get("validation_ids")
    if (not train or not valid or len(set(train)) != len(train) or set(train).intersection(valid)
            or train != declared[0].get("train_ids") or valid != declared[0].get("validation_ids")):
        raise EvidenceNotComparable(["CONFIRMATION_HOLDOUT_REQUIRED"])
    return digest([train, valid])


def resolve_evidence(reference, *, project, task_spec, plugin=None, include_episode_scores=False):
    """Resolve full sealed evidence. Unpaired official scores fail closed."""
    from harness.oof_revalidation import evidence_csv_options, rederive_primary_score
    from harness.plugins import TaskPluginContext, load_task_plugin
    project = _project(project)
    reference = asdict(reference) if isinstance(reference, EvidenceRef) else reference
    if reference["kind"] != "full_run":
        raise EvidenceNotComparable(["UNSUPPORTED_METRIC_PROTOCOL"])
    directory = (project.artifacts_dir / reference["id"]).resolve()
    directory.relative_to(project.artifacts_dir.resolve())
    context = TaskPluginContext(project.root, project.task_config_path, task_spec, project.plugin_id or "default")
    plugin = plugin or load_task_plugin(project.plugin_id, context)
    manifest = validate_run(directory, task_spec, plugin=plugin, project_root=project.root)
    if manifest["exp_id"] != reference["id"]:
        raise EvidenceNotComparable(["IDENTITY_MISMATCH"])
    cfg = yaml.safe_load((directory / "run_config.yaml").read_text(encoding="utf-8"))
    partition = cfg.get("validation", {}).get("partition", "oof")
    if partition != reference["partition"]:
        raise EvidenceNotComparable(["IDENTITY_MISMATCH"])
    confirmation = _confirmation_split(directory, task_spec, cfg) if partition == "confirmation" else None
    options = evidence_csv_options(directory, manifest, task_spec.id_column)
    report = rederive_primary_score(directory, task_spec=task_spec, plugin=plugin, plugin_context=context,
                                  csv_options=options, include_episode_scores=include_episode_scores)
    if not report["ok"]:
        raise EvidenceNotComparable(["EVIDENCE_MISSING"])
    truth = pd.read_csv(directory / "evaluation_truth.csv", **options)
    frame = pd.read_csv(directory / "oof_predictions.csv", **options)
    variant = report.get("selection_variant")
    if "input_variant" in frame:
        if variant is None and frame.input_variant.nunique() != 1:
            raise EvidenceNotComparable(["UNSUPPORTED_METRIC_PROTOCOL"])
        if variant is not None:
            frame = frame[frame.input_variant == variant].reset_index(drop=True)
    from harness.audit_gate import align_prediction_frames
    truth, _ = align_prediction_frames(truth, frame.drop(columns=[c for c in ("fold", "input_variant", "split") if c in frame and c not in truth]), [task_spec.id_column])
    # Keep original fold/variant for comparison identity; align only its row order.
    positions = {v: i for i, v in enumerate(frame[task_spec.id_column])}
    frame = frame.iloc[[positions[v] for v in truth[task_spec.id_column]]].reset_index(drop=True)
    identity = {k: manifest.get(k) for k in ("task_sha256", "scorer_sha256", "custom_scorer_sha256", "data_sha256", "split_sha256")}
    if confirmation:
        identity["confirmation_split_sha256"] = confirmation
    identity.update(partition=partition, coverage=digest(list(truth[task_spec.id_column])),
                    scope=digest(frame[[c for c in (task_spec.id_column, "fold", "input_variant", "split") if c in frame]].to_dict("list")),
                    truth_sha256=sha256(directory / "evaluation_truth.csv"),
                    class_order={c: frame[c].tolist() for c in frame if c.startswith("classes_")})
    return dict(reference=reference, directory=directory, manifest=manifest, cfg=cfg, truth=truth, frame=frame,
                plugin=plugin, context=context, score=report["recomputed"], identity=identity,
                episode_scores=report.get("episode_scores"),
                evidence_sha256=digest(manifest), config_sha256=digest(cfg))


def _execution_binding(project, task_spec, cfg, registration):
    contract = registration.get("intervention_contract")
    if contract is None:
        return None  # Existing comparison slots predate intervention verification.
    return digest({"contract": contract, "execution": normalized_execution(project.root, task_spec, cfg)})


def _matching_comparison_slot(project, registration, run):
    """Match local or imported run configuration to the original reservation."""
    rule_id = registration["rule_id"]
    multiplicity = registration["rule"]["multiplicity"]
    family_id = multiplicity["family_id"]
    candidate_id = run["reference"]["id"]
    research = run["cfg"].get("research", {})
    path = policy_directory(project) / "comparison_families.json"
    family = json.loads(path.read_text(encoding="utf-8"))["families"][family_id]
    slot = family["slots"].get(rule_id + ":" + candidate_id)
    if (not slot or slot["rule_id"] != rule_id or slot["candidate_id"] != candidate_id
            or research.get("decision_rule_id") != rule_id
            or family["control_sha256"] != registration["control_evidence_sha256"]
            or family["max_comparisons"] != multiplicity["max_comparisons"]
            or any(registration.get(k) and research.get(k) != registration[k]
                   for k in ("probe_plan_id", "insight_id"))):
        return None
    remote_match = (slot.get("remote") and slot.get("source_config_sha256")
                    and run["manifest"].get("config_sha256") == slot["source_config_sha256"]
                    and research == slot.get("captured_research"))
    if slot["config_sha256"] != run["config_sha256"] and not remote_match:
        return None
    if slot.get("intervention_sha256") != _execution_binding(project, run["context"].task_spec, run["cfg"], registration):
        return None
    return dict(family_id=family_id, index=slot["index"], max_comparisons=family["max_comparisons"])


def verified_comparison_evidence(project, evaluation_id, *, task_spec=None, plugin=None):
    """Recheck an indexed, preregistered comparison without writing new receipts."""
    from harness.task_spec import load_active_task_spec

    project = _project(project)
    directory = policy_directory(project)
    if not isinstance(evaluation_id, str) or not re.fullmatch(r"evaluation-[a-f0-9]{64}", evaluation_id):
        raise ValueError("Invalid evaluation ID")
    index = json.loads((directory / "evaluations.json").read_text(encoding="utf-8"))
    if evaluation_id not in index["evaluations"].values():
        raise ValueError("Evaluation is not indexed in this workspace")
    receipt = read_decision_evaluation(directory / f"{evaluation_id}.json")
    if index["evaluations"].get(_evaluation_key(receipt)) != evaluation_id:
        raise ValueError("Evaluation index does not match the comparison")
    if (not receipt["preregistered"] or receipt["checks"]["identity"] != "pass"
            or receipt["candidate"]["id"] == receipt["control"]["id"]):
        raise ValueError("A preregistered paired comparison is required")
    spec = task_spec or load_active_task_spec(project.task_config_path)
    registration = load_registration(project, receipt["rule_id"])
    if (registration["rule_sha256"] != receipt["rule_sha256"]
            or registration["rule"]["control"] != receipt["control"]
            or registration["control_evidence_sha256"] != receipt["evidence_sha256"]["control"]
            or registration["comparison_identity_sha256"] != receipt["comparison_identity_sha256"]
            or registration["policy_sha256"] != receipt["policy_sha256"]
            or digest(resolve_research_policy(project, spec).to_dict()) != receipt["policy_sha256"]):
        raise ValueError("Evaluation registration or policy changed")
    runs = {}
    for role in ("candidate", "control"):
        run = resolve_evidence(receipt[role], project=project, task_spec=spec, plugin=plugin)
        if (run["evidence_sha256"] != receipt["evidence_sha256"][role]
                or run["identity"]["truth_sha256"] != receipt["evidence_sha256"]["truth"]
                or digest(run["identity"]) != receipt["comparison_identity_sha256"]):
            raise ValueError(f"Evaluation no longer matches the {role} run")
        runs[role] = run
    slot = _matching_comparison_slot(project, registration, runs["candidate"])
    if not slot or slot != receipt["comparison_slot"]:
        raise ValueError("Evaluation no longer matches the preregistered comparison slot")
    return receipt, runs


def verified_gain_evidence(project, evaluation_id, *, task_spec=None, plugin=None):
    """Require a supported gain in addition to the live paired comparison."""
    receipt, runs = verified_comparison_evidence(project, evaluation_id, task_spec=task_spec, plugin=plugin)
    interval = receipt.get("uncertainty") or {}
    if (receipt["outcome"] != "supported"
            or any(receipt["checks"][key] != "pass" for key in ("metric_gain", "uncertainty"))
            or (receipt["gain"] or 0) <= 0 or (interval.get("lower_bound") or 0) <= 0
            or interval.get("units", 0) < 2 or interval.get("invalid_resamples")):
        raise ValueError("A supported preregistered gain is required")
    return receipt, runs


def register_decision_rule(rule, *, project, task_spec, plugin=None, intervention_paths=None,
                           confounder_review=None, ablation_plan=None):
    project, rule = _project(project), _rule(rule)
    contract = intervention_contract(intervention_paths, confounder_review, ablation_plan)
    policy = resolve_research_policy(project, task_spec)
    _validate_rule_policy(rule, policy, task_spec)
    control = resolve_evidence(rule.control, project=project, task_spec=task_spec, plugin=plugin)
    registration = dict(rule_id="rule-" + uuid.uuid4().hex, rule=rule.to_dict(), rule_sha256=digest(rule.to_dict()),
                        intervention_contract=contract,
                        registered_at=utc_now(), policy_sha256=digest(policy.to_dict()),
                        policy=policy.to_dict(),
                        control_evidence_sha256=control["evidence_sha256"], comparison_identity_sha256=digest(control["identity"]))
    directory = policy_directory(project)
    with workspace_lock(directory):
        with transaction(directory / "comparison_families.json", {"families": {}}) as state:
            family = state["families"].setdefault(rule.multiplicity["family_id"], {
                "max_comparisons": rule.multiplicity["max_comparisons"], "control_sha256": control["evidence_sha256"], "slots": {}})
            if family["max_comparisons"] != rule.multiplicity["max_comparisons"] or family["control_sha256"] != control["evidence_sha256"]:
                raise ValueError("Comparison family cannot change control or horizon")
            family.setdefault("intervention_digests", {})[registration["rule_id"]] = digest(contract)
        atomic_write_json(directory / (registration["rule_id"] + ".json"), registration)
    return registration


def load_registration(project, rule_id):
    if not isinstance(rule_id, str) or not rule_id.startswith("rule-") or not rule_id[5:].isalnum():
        raise ValueError("Invalid rule_id")
    value = json.loads((policy_directory(project) / (rule_id + ".json")).read_text(encoding="utf-8"))
    if value["rule_id"] != rule_id or digest(value["rule"]) != value["rule_sha256"]:
        raise ValueError("Corrupt rule registration")
    directory = policy_directory(project)
    state = json.loads((directory / "comparison_families.json").read_text(encoding="utf-8"))
    family = state["families"][value["rule"]["multiplicity"]["family_id"]]
    expected = family.get("intervention_digests", {}).get(rule_id)
    if expected is not None or "intervention_contract" in value:
        if expected != digest(value.get("intervention_contract")):
            raise ValueError("Intervention contract changed since preregistration")
    return value


def verify_probe_link(project, research):
    """A linked structured plan cannot be downgraded to an unregistered run."""
    plan_id, insight_id = research.get("probe_plan_id"), research.get("insight_id")
    if not (plan_id or insight_id):
        return
    from harness.research_memory import validate_research_state
    from harness.state_store import read_json_state
    state = read_json_state(_project(project).artifacts_dir / "research_memory.json",
                            default_factory=lambda: {"entries": []}, validate=validate_research_state)
    plans = [p for p in state["entries"] if p["kind"] == "probe_plan"]
    plan = next((p for p in reversed(plans) if p["id"] == plan_id), None)
    if plan is None and insight_id:
        plan = next((p for p in reversed(plans) if p.get("insight_id") == insight_id), None)
    if plan and plan.get("rule_id") and (plan["rule_id"] != research.get("decision_rule_id")
                                        or plan["id"] != plan_id or plan["insight_id"] != insight_id):
        raise ValueError("INTERVENTION_PLAN_LINK: supply the registered insight_id, probe_plan_id "
                         "and decision_rule_id together")


def reserve_comparison_slot(project, task_spec, cfg, *, plugin=None, resolved_scope=None):
    """Called by the runner before training, never by post-hoc decision notes."""
    research = cfg.get("research", {})
    verify_probe_link(project, research)
    rule_id = research.get("decision_rule_id")
    if not rule_id:
        return None
    project = _project(project)
    if resolved_scope is None:
        from harness.run_data import resolve_execution_scope
        resolved_scope = resolve_execution_scope(project, cfg, task_spec=task_spec, plugin=plugin)
    if not resolved_scope.get("resolved") or not resolved_scope.get("complete_selection"):
        raise ValueError("VALIDATION_SCOPE_INCOMPLETE: partial runs cannot reserve full-run comparisons")
    registration = load_registration(project, rule_id)
    if registration.get("probe_plan_id") and research.get("probe_plan_id") != registration["probe_plan_id"]:
        raise ValueError("research.probe_plan_id must match the registered rule's plan")
    if registration.get("insight_id") and research.get("insight_id") != registration["insight_id"]:
        raise ValueError("research.insight_id must match the registered rule's insight")
    rule = _rule(registration["rule"])
    policy = resolve_research_policy(project, task_spec)
    _validate_rule_policy(rule, policy, task_spec)
    if registration["policy_sha256"] != digest(policy.to_dict()):
        raise ValueError("Policy changed since preregistration; register a new probe")
    candidate_id = cfg["experiment"]["id"]
    manifest = project.artifacts_dir / candidate_id / "artifact_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["status"] == "COMPLETED":
        raise ValueError("Cannot preregister a completed result")
    contract = registration.get("intervention_contract")
    if contract is not None:
        control = resolve_evidence(rule.control, project=project, task_spec=task_spec, plugin=plugin)
        if control["evidence_sha256"] != registration["control_evidence_sha256"]:
            raise ValueError("Intervention control changed since preregistration")
        changes = changed_settings(normalized_execution(project.root, task_spec, control["cfg"]),
                                   normalized_execution(project.root, task_spec, cfg))
        enforce_intervention(assess_intervention(contract, changes))
    binding = _execution_binding(project, task_spec, cfg, registration)
    with transaction(policy_directory(project) / "comparison_families.json", {"families": {}}) as state:
        family = state["families"][rule.multiplicity["family_id"]]
        key = rule_id + ":" + candidate_id
        reservation = family["slots"].get(key)
        if reservation:
            if reservation["config_sha256"] != digest(cfg) or reservation.get("intervention_sha256") != binding:
                raise ValueError("Reserved candidate configuration changed")
            return reservation
        if len(family["slots"]) >= family["max_comparisons"]:
            raise DecisionRuleNotSatisfied(["COMPARISON_BUDGET_EXHAUSTED"])
        reservation = dict(rule_id=rule_id, candidate_id=candidate_id, index=len(family["slots"]) + 1,
                           intervention_sha256=binding,
                           config_sha256=digest(cfg), reserved_at=utc_now(), probe_plan_id=research.get("probe_plan_id"))
        family["slots"][key] = reservation
        return reservation


def prepare_remote_research(project, config_path, *, effective_config=None):
    """Reserve on the originating workspace before cloud dispatch.

    A small capsule travels with code/config, never the control's training data
    or sealed predictions. The canonical workspace evaluates imported results.
    """
    from harness.stagnation import StagnationController
    from harness.task_spec import load_active_task_spec
    project = _project(project)
    config_path = project.root / config_path
    cfg = effective_config if effective_config is not None else (yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
    from harness.run_data import resolve_execution_scope
    scope = resolve_execution_scope(project, cfg)
    if not scope["complete_selection"]:
        raise ValueError("VALIDATION_SCOPE_INCOMPLETE: full dispatch requires resolved complete validation")
    research = cfg.get("research", {})
    from harness.citation_audit import (
        _audit_scope,
        build_portable_citation_bundle,
        enforce_citation_admission,
    )
    grounding = cfg.get("grounding") or {}
    citation_dependencies = list(cfg.get("citation_dependencies") or [])
    citation_dependencies.extend(research.get("citation_dependencies") or [])
    citation_dependencies.extend(grounding.get("citation_dependencies") or [])
    citation_dependencies.extend(grounding.get("audit_receipts") or [])
    citation_dependencies = list(dict.fromkeys(citation_dependencies))
    # Keep the selected receipt objects intact for local validation. Their
    # originating paths are deliberately omitted from the remote capsule.
    citation_admission = enforce_citation_admission(
        project.root, cfg, action="remote_research_prepare")
    if citation_admission.get("admission") == "blocked":
        raise ValueError("CITATION_ADMISSION_BLOCKED: " + str(citation_admission.get("reason")))
    candidate_id = cfg["experiment"]["id"]
    from harness.macro_research import enforce_retrospective
    enforce_retrospective(project, cfg=cfg, recovery_probe=bool(research.get("recovery_probe_id")))
    blocker = StagnationController(project).check_action("run_full_validation",
        recovery_probe_id=research.get("recovery_probe_id"), candidate_id=candidate_id,
        insight_id=research.get("insight_id"), probe_plan_id=research.get("probe_plan_id"),
        decision_rule_id=research.get("decision_rule_id"))
    if blocker:
        raise DecisionRuleNotSatisfied(["STAGNATION_PAUSE"])
    has_rule = bool(research.get("decision_rule_id"))
    if not has_rule:
        verify_probe_link(project, research)
    citation_required = bool(citation_dependencies) or grounding.get("source_type") == "kaggle_discussion"
    if not has_rule and not citation_required:
        return None
    registration, reservation = None, None
    if has_rule:
        spec = load_active_task_spec(project.task_config_path)
        reserve_comparison_slot(project, spec, cfg)
        registration = load_registration(project, research["decision_rule_id"])
        rule = _rule(registration["rule"])
        with transaction(policy_directory(project) / "comparison_families.json", {"families": {}}) as state:
            slot = state["families"][rule.multiplicity["family_id"]]["slots"][registration["rule_id"] + ":" + candidate_id]
            slot.update(remote=True, source_config_sha256=sha256(config_path), captured_research=research)
            reservation = dict(slot)
    scope = _audit_scope(project.root)
    citation_bundle = build_portable_citation_bundle(project.root, citation_dependencies) if citation_dependencies else None
    capsule = dict(schema_version=1, exp_id=candidate_id, source_config_sha256=sha256(config_path),
                   registration=registration, reservation=reservation,
                   citation_admission=citation_admission,
                   citation_bundle=citation_bundle,
                   citation_bundle_sha256=citation_bundle.get("bundle_sha256") if citation_bundle else None,
                   citation_scope={"task_id": scope["task_id"], "scorer_sha256": scope["scorer_sha256"]})
    capsule["capsule_sha256"] = digest(capsule)
    path = project.root / ".ai-harness/research_execution" / (candidate_id + ".json")
    atomic_write_json(path, capsule)
    return path


def validate_remote_research_capsule(project, config_path, cfg):
    """Validate the dispatched source config before remote training starts."""
    project = _project(project)
    research = cfg.get("research", {})
    grounding = cfg.get("grounding") or {}
    dependencies = list(cfg.get("citation_dependencies") or [])
    dependencies.extend(research.get("citation_dependencies") or [])
    dependencies.extend(grounding.get("citation_dependencies") or [])
    dependencies.extend(grounding.get("audit_receipts") or [])
    citation_required = bool(dependencies) or grounding.get("source_type") == "kaggle_discussion"
    has_rule = bool(research.get("decision_rule_id"))
    if os.environ.get("AI_HARNESS_REMOTE_KERNEL") != "1" or not has_rule and not citation_required:
        return False
    candidate_id = cfg["experiment"]["id"]
    path = project.root / ".ai-harness/research_execution" / (candidate_id + ".json")
    capsule = json.loads(path.read_text(encoding="utf-8"))
    capsule_hash = capsule.pop("capsule_sha256", None)
    if capsule_hash != digest(capsule):
        raise ValueError("Remote research capsule digest mismatch")
    capsule["capsule_sha256"] = capsule_hash
    if capsule.get("exp_id") != candidate_id or capsule.get("source_config_sha256") != sha256(config_path):
        raise ValueError("Remote research capsule/config binding mismatch")
    if has_rule:
        registration = capsule.get("registration") or {}
        reservation = capsule.get("reservation") or {}
        if (registration.get("rule_id") != research["decision_rule_id"] or
            digest(registration.get("rule")) != registration.get("rule_sha256") or
            reservation.get("captured_research") != research):
            raise ValueError("Remote research rule capsule/config binding mismatch")
        if registration.get("intervention_contract") is not None:
            from harness.task_spec import load_active_task_spec
            spec = load_active_task_spec(project.task_config_path)
            if reservation.get("intervention_sha256") != _execution_binding(project, spec, cfg, registration):
                raise ValueError("Remote intervention binding mismatch")
    citation_admission = capsule.get("citation_admission") or {"admission": "not_applicable"}
    if citation_required:
        from harness.citation_audit import validate_portable_citation_bundle
        scope = capsule.get("citation_scope") or {}
        expected_claims = list(cfg.get("citation_claims") or [])
        expected_claims.extend(research.get("citation_claims") or [])
        expected_claims.extend(grounding.get("citation_claims") or [])
        portable = validate_portable_citation_bundle(
            capsule.get("citation_bundle") or {}, expected_task_id=scope.get("task_id"),
            expected_scorer_sha256=scope.get("scorer_sha256"), expected_claims=expected_claims)
        if (portable.get("admission") != "allowed" or
            portable.get("receipt_digests") != citation_admission.get("receipt_digests")):
            raise ValueError("Remote citation receipt binding mismatch")
        citation_admission = portable
    return {"citation_admission": citation_admission,
            "citation_bundle_sha256": capsule.get("citation_bundle_sha256"),
            "research_rule_validated": has_rule}


def paired_metric_bootstrap(truth, candidate, control, scorer, *, direction="maximize", confidence_level=.95,
                            max_comparisons=1, resamples=10000, seed=42, groups=None, strata=None,
                            two_sided=False):
    """Paired metric bootstrap with a one-sided lower bound by default.

    scorer(truth, predictions, sampled_indices) recomputes the actual metric.
    Whole groups are sampled together; stratification applies only to IID rows.
    """
    if (resamples < 1000 or max_comparisons < 1 or not .5 < confidence_level < 1 or
        direction not in {"maximize", "minimize"} or len(truth) != len(candidate) or len(truth) != len(control)):
        raise ValueError("Invalid paired bootstrap protocol")
    if groups is not None and strata is not None:
        raise ValueError("Row stratification cannot override dependent units")
    n = len(truth)
    if n < 2:
        raise ValueError("Insufficient comparison units")
    if groups is not None:
        labels = pd.Series(groups)
        if len(labels) != n or labels.isna().any():
            raise ValueError("Invalid group membership")
        units = list(labels.groupby(labels, sort=False, observed=True).indices.values())
        if len(units) < 2:
            raise EvidenceNotComparable(["INSUFFICIENT_INDEPENDENT_UNITS"])
    else:
        units = None
    if strata is not None:
        labels = pd.Series(strata)
        if len(labels) != n or labels.isna().any():
            raise ValueError("Invalid strata")
        strata_indices = list(labels.groupby(labels, sort=False, observed=True).indices.values())
        if len(strata_indices) == n:
            raise EvidenceNotComparable(["INSUFFICIENT_INDEPENDENT_UNITS"])
    else:
        strata_indices = None
    rng, gains, invalid = np.random.default_rng(seed), [], 0
    differences = (scorer.paired_differences(candidate, control, rng, resamples, units, strata_indices)
                   if isinstance(scorer, PreparedF1) else None)
    if differences is not None:
        valid = np.isfinite(differences)
        invalid = int((~valid).sum())
        gains = (differences[valid] if direction == "maximize" else -differences[valid]).tolist()
    else:
        for _ in range(resamples):
            if units is not None:
                indices = np.concatenate([units[i] for i in rng.integers(0, len(units), size=len(units))])
            elif strata_indices is not None:
                indices = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata_indices])
            else:
                indices = rng.integers(0, n, n)
            try:
                a, b = scorer(truth, candidate, indices), scorer(truth, control, indices)
                gain = float(a - b if direction == "maximize" else b - a)
                if not math.isfinite(gain):
                    raise ValueError("Undefined bootstrap metric")
                gains.append(gain)
            except (ValueError, KeyError, IndexError, ZeroDivisionError):
                invalid += 1
    alpha = (1 - confidence_level) / max_comparisons / (2 if two_sided else 1)
    return dict(method="paired_bootstrap", unit="group" if groups is not None else "row", units=len(units) if units is not None else n,
                resamples=resamples, seed=seed, alpha=alpha, lower_bound=float(np.quantile(gains, alpha)) if gains else None,
                upper_bound=float(np.quantile(gains, 1 - alpha)) if two_sided and gains else None,
                invalid_resamples=invalid)


def _prepare_f1(task_spec, candidate, control):
    """Encode one fixed label vocabulary once for both sides of a paired bootstrap."""
    from harness.evaluation import _normalize_class_array, _normalize_class_value
    from harness.oof_revalidation import build_variant_predictions
    from harness.plugins import TaskPlugin
    from harness.task_spec import UniversalTaskSpec

    if (len(task_spec.subtasks) != 1 or
            type(task_spec).evaluate_predictions is not UniversalTaskSpec.evaluate_predictions):
        return None
    sub = next(iter(task_spec.subtasks.values()))
    if (sub.task_type not in {"binary_classification", "multiclass_classification"}
            or not sub.classes or sub.column_prefix or sub.condition or sub.weight <= 0
            or metric_name(sub.primary_metric) not in F1_METRICS):
        return None
    for item in (candidate, control):
        if (type(item["plugin"]).evaluate_predictions is not TaskPlugin.evaluate_predictions
                or item["cfg"].get("paths", {}).get("metrics_evaluator")):
            return None
    truth = candidate["truth"]
    if not np.asarray(task_spec.compute_evaluation_masks(truth)[sub.id]).all():
        return None
    classes = {_normalize_class_value(c): i for i, c in enumerate(sub.classes)}
    size = len(classes)
    if size != len(sub.classes):
        return None

    def encode(values):
        labels = _normalize_class_array(values)
        if labels.shape != (len(truth),):
            return None
        try:
            return np.fromiter(map(classes.__getitem__, labels), dtype=np.intp, count=len(labels))
        except KeyError:
            return None

    y = encode(truth[sub.column or sub.id].to_numpy())
    if y is None:
        return None
    prepared = {}

    score = PreparedF1(y, prepared, size, metric_name(sub.primary_metric), sub.weight)

    for item in (candidate, control):
        frame = item["frame"]
        mapping = build_variant_predictions(frame, task_spec)
        keys = {f"pred_{sub.id}", f"pred_{sub.column or sub.id}"} & mapping.keys()
        if len(keys) != 1:
            return None
        predictions = encode(mapping[keys.pop()])
        if predictions is None:
            return None
        prepared[id(frame)] = predictions
        if not math.isclose(score(truth, frame, slice(None)), item["score"], rel_tol=1e-9, abs_tol=1e-12):
            return None
    return score


def evaluate_decision_rule(rule, candidate, *, project, task_spec, plugin=None, registration=None):
    from harness.oof_revalidation import build_variant_predictions, score_predictions
    project, rule = _project(project), _rule(rule)
    candidate = asdict(candidate) if isinstance(candidate, EvidenceRef) else candidate
    policy = resolve_research_policy(project, task_spec)
    _validate_rule_policy(rule, policy, task_spec)
    receipt = DecisionEvaluationV1(schema_version=1, evaluation_id="evaluation-" + uuid.uuid4().hex,
        rule_id=registration["rule_id"] if registration else "retrospective", rule_sha256=digest(rule.to_dict()),
        policy_sha256=digest(policy.to_dict()), comparison_identity_sha256=None, candidate=candidate, control=rule.control,
        evidence_sha256=dict(candidate=None, control=None, truth=None), metric=rule.metric, direction=rule.direction,
        candidate_score=None, control_score=None, gain=None, minimum_effect=rule.minimum_effect,
        threshold_origin=policy.policy_id, uncertainty=None, comparison_slot=None, preregistered=False,
        independent_confirmation=False, checks=dict(identity="inconclusive", metric_gain="inconclusive", score_target="not_required" if rule.score_target is None else "inconclusive", uncertainty="inconclusive"),
        outcome="inconclusive", reason_codes=[], evaluated_at=utc_now())
    reasons = receipt["reason_codes"]
    try:
        a = resolve_evidence(candidate, project=project, task_spec=task_spec, plugin=plugin)
        b = resolve_evidence(rule.control, project=project, task_spec=task_spec, plugin=plugin)
        receipt["evidence_sha256"] = dict(candidate=a["evidence_sha256"], control=b["evidence_sha256"], truth=sha256(a["directory"] / "evaluation_truth.csv"))
        if a["identity"] != b["identity"] or candidate["partition"] != rule.control["partition"]:
            raise EvidenceNotComparable(["IDENTITY_MISMATCH"])
        receipt["comparison_identity_sha256"] = digest(a["identity"])
        receipt["checks"]["identity"] = "pass"
        verified_registration = load_registration(project, registration["rule_id"]) if registration else None
        if verified_registration and verified_registration != registration:
            raise EvidenceNotComparable(["NOT_PREREGISTERED"])
        if registration:
            if (registration["rule_sha256"] != receipt["rule_sha256"] or registration["policy_sha256"] != receipt["policy_sha256"] or
                registration["control_evidence_sha256"] != b["evidence_sha256"]):
                raise EvidenceNotComparable(["IDENTITY_MISMATCH"])
            receipt["comparison_slot"] = _matching_comparison_slot(project, registration, a)
            receipt["preregistered"] = receipt["comparison_slot"] is not None
        if not receipt["preregistered"]:
            reasons.append("NOT_PREREGISTERED")
        # Both sealed runs have passed the same holdout and identity checks above.
        receipt["independent_confirmation"] = bool(a["identity"].get("confirmation_split_sha256"))
        if policy.require_confirmation_for_adaptive_search and not receipt["independent_confirmation"]:
            reasons.append("CONFIRMATION_REQUIRED")
        def selected_score(result):
            if rule.metric["scope"] == "primary":
                return float(result["primary_score"])
            target = rule.metric["subtask_id"]
            detail = result.get("subtasks", {}).get(target, result.get(target))
            if not isinstance(detail, dict) or rule.metric["name"] not in detail:
                if isinstance(detail, dict) and metric_name(detail.get("metric", "")) == rule.metric["name"] and "score" in detail:
                    return float(detail["score"])
                raise EvidenceNotComparable(["UNSUPPORTED_METRIC_PROTOCOL"])
            return float(detail[rule.metric["name"]])
        if rule.metric["scope"] == "primary":
            cs, bs = float(a["score"]), float(b["score"])
        else:
            scores = []
            for item in (a, b):
                result = score_predictions(task_spec, item["plugin"], item["context"], item["cfg"], item["truth"], build_variant_predictions(item["frame"], task_spec))
                scores.append(selected_score(result))
            cs, bs = scores
        gain = cs - bs if rule.direction == "maximize" else bs - cs
        if rule.minimum_effect["scale"] == "relative":
            if bs == 0:
                raise EvidenceNotComparable(["UNSUPPORTED_METRIC_PROTOCOL"])
            gain /= abs(bs)
        receipt.update(candidate_score=cs, control_score=bs, gain=gain)
        clears = gain >= rule.minimum_effect["value"] if rule.comparator == "gte" else gain > rule.minimum_effect["value"]
        if gain <= 0:
            reasons.append("ZERO_GAIN" if gain == 0 else "BELOW_MINIMUM_EFFECT")
        elif not clears:
            reasons.append("BELOW_MINIMUM_EFFECT")
        receipt["checks"]["metric_gain"] = "pass" if gain > 0 and clears else "fail"
        if rule.score_target:
            target = rule.score_target
            operators = {"gte": lambda x, y: x >= y, "gt": lambda x, y: x > y, "lte": lambda x, y: x <= y, "lt": lambda x, y: x < y}
            passes = operators[target["operator"]](cs, target["value"])
            receipt["checks"]["score_target"] = "pass" if passes else "fail"
            if not passes:
                reasons.append("SCORE_TARGET_FAILED")
        if receipt["checks"]["metric_gain"] == "fail" or receipt["checks"]["score_target"] == "fail":
            receipt["outcome"] = "rejected"
            validate_document("decision_evaluation", receipt)
            write_decision_evaluation(project, receipt)
            return receipt
        # Revalidate live evidence and registration above before reusing expensive uncertainty.
        cached = _cached_evaluation(project, receipt)
        if cached is not None:
            return cached
        uncertainty = rule.uncertainty
        if uncertainty["method"] != "paired_bootstrap":
            raise EvidenceNotComparable(["UNSUPPORTED_METRIC_PROTOCOL"])
        unit_column = uncertainty["unit_column"]
        stratify = uncertainty["stratify_column"]
        if unit_column and unit_column not in a["truth"] or stratify and stratify not in a["truth"]:
            raise EvidenceNotComparable(["UNSUPPORTED_METRIC_PROTOCOL"])
        if rule.metric["name"] == "roc_auc" and uncertainty["unit"] == "row" and not stratify:
            stratify = task_spec.primary_target
        def scorer(truth, frame, indices):
            sampled_truth, sampled_frame = truth.iloc[indices].copy(), frame.iloc[indices].copy()
            sampled_truth[task_spec.id_column] = np.arange(len(indices))
            sampled_frame[task_spec.id_column] = np.arange(len(indices))
            result = score_predictions(task_spec, a["plugin"], a["context"], a["cfg"], sampled_truth,
                                       build_variant_predictions(sampled_frame, task_spec))
            return selected_score(result)
        if rule.metric["scope"] == "primary" and rule.metric["name"] in F1_METRICS:
            scorer = _prepare_f1(task_spec, a, b) or scorer

        if (rule.metric["scope"] == "subtask" and rule.metric["name"] == "macro_f1" and
                not any(item["cfg"].get("paths", {}).get("metrics_evaluator") for item in (a, b))):
            prepare = getattr(a["plugin"], "prepare_subtask_macro_f1", None)
            if prepare:
                prepared = {}
                rows = np.arange(len(a["truth"]))
                check_rows = np.repeat(rows[::2], 2)
                for item, expected in ((a, cs), (b, bs)):
                    frame = item["frame"]
                    predictions = build_variant_predictions(frame, task_spec)
                    try:
                        fast = prepare(item["context"], item["truth"], predictions, rule.metric["subtask_id"])
                        if (fast is None or fast(rows) != expected
                                or fast(check_rows) != scorer(a["truth"], frame, check_rows)):
                            break
                    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError):
                        break
                    prepared[id(frame)] = fast
                if len(prepared) == 2:
                    def scorer(truth, frame, indices):
                        return prepared[id(frame)](indices)

        # Exact additive metrics avoid rebuilding DataFrames and unrelated metric
        # diagnostics on every resample. Custom scorers and routing keep the full
        # plugin adapter. Verify the fast adapter against both recomputed scores.
        from harness.plugins import TaskPlugin
        active = [s for s in task_spec.subtasks.values() if s.weight > 0]
        if (type(a["plugin"]).evaluate_predictions is TaskPlugin.evaluate_predictions and
            not a["cfg"].get("paths", {}).get("metrics_evaluator") and len(active) == 1 and
            not active[0].column_prefix and rule.metric["scope"] == "primary" and rule.metric["name"] in {"accuracy", "rmse", "mae"}):
            sub = active[0]
            mask = task_spec.compute_evaluation_masks(a["truth"])[sub.id]
            if np.asarray(mask).all():
                y = a["truth"][sub.column or sub.id].to_numpy()
                prepared = {}
                from harness.evaluation import _normalize_class_array
                for item in (a, b):
                    mapping = build_variant_predictions(item["frame"], task_spec)
                    p = np.asarray(mapping[f"pred_{sub.id}"])
                    if rule.metric["name"] == "accuracy":
                        losses = (_normalize_class_array(y) == _normalize_class_array(p)).astype(float)
                    else:
                        losses = (y.astype(float) - p.astype(float)) ** 2 if rule.metric["name"] == "rmse" else np.abs(y.astype(float) - p.astype(float))
                    prepared[id(item["frame"])] = losses
                    check_score = float(np.mean(losses))
                    if rule.metric["name"] == "rmse":
                        check_score = math.sqrt(check_score)
                    if not math.isclose(check_score, item["score"], rel_tol=1e-9, abs_tol=1e-12):
                        prepared = {}
                        break
                if prepared:
                    def scorer(truth, frame, indices):
                        value = float(np.mean(prepared[id(frame)][indices]))
                        return math.sqrt(value) if rule.metric["name"] == "rmse" else value
        interval = paired_metric_bootstrap(a["truth"], a["frame"], b["frame"], scorer, direction=rule.direction,
            confidence_level=uncertainty["confidence_level"], max_comparisons=rule.multiplicity["max_comparisons"],
            resamples=uncertainty["resamples"], seed=uncertainty["seed"],
            groups=a["truth"][unit_column] if unit_column else None,
            strata=a["truth"][stratify] if stratify and not unit_column else None)
        interval["unit"] = uncertainty["unit"]
        receipt["uncertainty"] = interval
        if interval["lower_bound"] is not None and interval["lower_bound"] > 0 and not interval["invalid_resamples"]:
            receipt["checks"]["uncertainty"] = "pass"
        else:
            reasons.append("UNCERTAINTY_NOT_CLEARED")
            receipt["checks"]["uncertainty"] = "fail"
        if receipt["checks"]["metric_gain"] == "fail" or receipt["checks"]["score_target"] == "fail":
            receipt["outcome"] = "rejected"
        elif not reasons:
            receipt["outcome"] = "supported"
    except EvidenceNotComparable as exc:
        reasons.extend(exc.reason_codes)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reasons.append("EVIDENCE_MISSING")
        # Preserve a useful diagnostic outside the schema-bound receipt.
        if isinstance(exc, DecisionRuleNotSatisfied):
            reasons.extend(exc.reason_codes)
    receipt["reason_codes"] = list(dict.fromkeys(reasons))
    validate_document("decision_evaluation", receipt)
    write_decision_evaluation(project, receipt)
    return receipt


def write_decision_evaluation(project, receipt):
    validate_document("decision_evaluation", receipt)
    directory = policy_directory(project)
    key = _evaluation_key(receipt)
    with workspace_lock(directory):
        index_path = directory / "evaluations.json"
        with transaction(index_path, {"evaluations": {}}) as state:
            previous = state["evaluations"].get(key)
            if previous:
                old = read_decision_evaluation(directory / (previous + ".json"))

                def scientific(value):
                    return {k: v for k, v in value.items() if k not in {"evaluation_id", "evaluated_at"}}

                if scientific(old) != scientific(receipt):
                    raise ValueError("DECISION_EVALUATION_INTEGRITY: receipt does not match live computation")
                receipt.clear()
                receipt.update(old)
            else:
                receipt["evaluation_id"] = "evaluation-" + digest({k: v for k, v in receipt.items() if k != "evaluation_id"})
                atomic_write_json(directory / (receipt["evaluation_id"] + ".json"), dict(receipt))
                state["evaluations"][key] = receipt["evaluation_id"]
            if receipt.get("uncertainty") is not None:
                with _EVALUATION_CACHE_LOCK:
                    _EVALUATION_CACHE[_cache_key(directory, receipt)] = copy.deepcopy(dict(receipt))
                    if len(_EVALUATION_CACHE) > _CACHE_LIMIT:
                        _EVALUATION_CACHE.popitem(last=False)
    from harness.stagnation import StagnationController
    states = StagnationController(project).reconcile_results([receipt])
    for state in states.values():
        if state["state"] != "paused_for_stagnation":
            continue
        key = state["comparison_identity_sha256"] + ":" + str(state["generation"])
        with transaction(directory / "pause_checkpoints.json", {"recorded": []}) as checkpoints:
            if key in checkpoints["recorded"]:
                continue
            checkpoints["recorded"].append(key)
        from harness.research_memory import ResearchMemory
        memory = ResearchMemory(project_root=_project(project).root)
        memory.checkpoint(summary="STAGNATION_PAUSE: " + str(state["consecutive_failures"]) + " comparable candidates missed the promotion rule.",
            next_action="Diagnose the failures and register one bounded recovery probe; submissions remain paused.")


def effective_outcome(entry):
    if entry.get("outcome") == "supported" and entry.get("verification_status") != "machine_evaluated":
        return "inconclusive"
    return entry.get("effective_outcome", entry.get("outcome", "inconclusive"))
