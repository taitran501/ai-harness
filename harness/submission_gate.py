"""One pre-dispatch authorization path for the tracker, CLI and Kaggle facade.

Permits are ephemeral single-use Python capabilities. Receipts and intents are
durable evidence, and cannot be loaded as permits. Unknown sends retain quota.
"""
from __future__ import annotations

import getpass
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from harness.artifacts import digest, sha256
from harness.audit_gate import enforce_dispatch_script_guard, evaluate_submission_candidate, semantic_prediction_hash
from harness.decision_rules import (evaluate_decision_rule, load_registration, policy_directory,
                                    resolve_evidence, resolve_research_policy, utc_now)
from harness.dispatch_audit import append_dispatch_event, read_submission_events
from harness.io_utils import atomic_write_json
from harness.plugins import TaskPluginContext, load_task_plugin
from harness.policy_schema import validate_document
from harness.project import HarnessProject
from harness.stagnation import StagnationController
from harness.state_store import workspace_lock
from harness.task_spec import load_active_task_spec

_ISSUER = object()
_PERMITS = {}


class SubmissionGateError(ValueError):
    def __init__(self, code, message=None, *, receipt=None):
        self.code = code
        self.blockers = [code]
        self.receipt = receipt
        super().__init__(code + (": " + message if message else ""))


class DispatchPermit:
    __slots__ = ("_token",)

    def __init__(self, issuer, token):
        if issuer is not _ISSUER:
            raise SubmissionGateError("INVALID_DISPATCH_PERMIT")
        self._token = token

    def __reduce__(self):
        raise TypeError("Dispatch permits cannot be serialized")


def consume_dispatch_permit(permit, *, file_name, competition, kernel=None, kernel_version=None):
    """Facade boundary: consume before constructing an SDK request."""
    if not isinstance(permit, DispatchPermit):
        raise SubmissionGateError("DISPATCH_PERMIT_REQUIRED")
    binding = _PERMITS.pop(permit._token, None)
    if not binding or time.monotonic() > binding["deadline"]:
        raise SubmissionGateError("EXPIRED_OR_CONSUMED_PERMIT")
    if (str(Path(file_name).resolve()) != binding["file_name"] or competition != binding["competition"] or
        kernel != binding["kernel"] or (None if kernel_version is None else str(kernel_version)) != binding["kernel_version"]
            or sha256(file_name) != binding["payload_sha256"]):
        raise SubmissionGateError("PERMIT_BINDING_MISMATCH")
    return binding


def _intent_states(events, competition):
    latest = {}
    for event in events:
        if event["competition"] == competition:
            latest[event["intent_id"]] = event
    return latest


REJECTION_LOG = Path(".ai-harness") / "submission_gate_rejections.jsonl"


def record_gate_rejection(project_root, competition, error, *, file_name=None, dry_run=False,
                          exp_id=None, kernel=None, kernel_version=None):
    """Append one refused dispatch attempt; logging never changes the refusal."""
    try:
        record = dict(schema_version=1, rejection_id="rejection-" + uuid.uuid4().hex, timestamp=utc_now(),
                      competition=competition, code=error.code, message=str(error)[:500],
                      file_name=str(file_name) if file_name is not None else None, exp_id=exp_id,
                      kernel=kernel, kernel_version=None if kernel_version is None else str(kernel_version),
                      dry_run=bool(dry_run))
        path = Path(project_root) / REJECTION_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass


def read_gate_rejections(project_root, limit=None):
    """Read refused dispatch attempts, skipping malformed lines."""
    path = Path(project_root) / REJECTION_LOG
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("code"):
            records.append(record)
    return records[-limit:] if limit else records


class SubmissionGate:
    def __init__(self, project_root=None):
        explicit = project_root or os.environ.get("HARNESS_PROJECT_ROOT")
        root = Path(explicit or Path.cwd()).resolve()
        # Never fall back to the installed framework when the caller has no workspace.
        if not (root / ".ai-harness/project.yaml").is_file():
            raise SubmissionGateError("WORKSPACE_REQUIRED", "Attach a task workspace and pass --project-root.")
        self.project = HarnessProject.discover(root)
        self.spec = load_active_task_spec(self.project.task_config_path)
        self.context = TaskPluginContext(self.project.root, self.project.task_config_path, self.spec, self.project.plugin_id or "default")
        self.plugin = load_task_plugin(self.project.plugin_id, self.context)
        self.directory = policy_directory(self.project)

    def _require_initial_baseline(self, exp_id):
        path = self.project.artifacts_dir / "competition_state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        gates = state.get("gates", {})
        if gates.get("baseline_locked") is not True or not gates.get("baseline_exp_id"):
            raise SubmissionGateError("BASELINE_REQUIRED", "Lock a verified baseline before the first dispatch.")
        if gates["baseline_exp_id"] != exp_id:
            raise SubmissionGateError("PROMOTION_EVIDENCE_REQUIRED")

    def _history(self, competition):
        events = read_submission_events(self.project.root)
        latest = _intent_states(events, competition)
        if any(e["event"] in {"sending", "unknown"} for e in latest.values()):
            raise SubmissionGateError("UNRESOLVED_DISPATCH", "Reconcile the uncertain provider send before retrying.")
        refs, payloads, accounted_refs = [], [], set()
        for intent_id, event in latest.items():
            if event["event"] not in {"submitted", "reconciled", "prepared"}:
                continue
            intent_path = self.project.root / ".ai-harness/submission_intents" / (intent_id + ".json")
            intent = json.loads(intent_path.read_text(encoding="utf-8"))
            if intent["competition"] != competition or intent["payload_sha256"] != event["payload_sha256"]:
                raise SubmissionGateError("HISTORY_INCOMPLETE")
            if event["event"] == "prepared":
                # Outstanding authorized sends reserve quota but are not comparison history yet.
                continue
            frame_path = Path(intent["prediction_snapshot"])
            if not frame_path.is_file() or sha256(frame_path) != intent["prediction_file_sha256"]:
                raise SubmissionGateError("HISTORY_INCOMPLETE", "A prior submitted prediction snapshot is missing or changed.")
            refs.append(dict(id=intent_id, path=str(frame_path), source="dispatched", exp_id=intent["exp_id"], provider_ref=event["provider_ref"]))
            payloads.append(intent["payload_sha256"])
            if event["provider_ref"] is not None:
                accounted_refs.add(str(event["provider_ref"]))
        # Import available legacy sends, failing closed for missing bytes or malformed lines.
        legacy = self.project.root / ".ai-harness/dispatch_log.jsonl"
        legacy_entries = []
        if legacy.exists():
            for line in legacy.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except ValueError as exc:
                    raise SubmissionGateError("HISTORY_INCOMPLETE") from exc
                if entry.get("kind") == "submission" and entry.get("competition") == competition and str(entry.get("ref")) not in accounted_refs:
                    legacy_entries.append(entry)
        # A legacy registered remote score is also evidence of prior dispatch.
        registry = self.project.artifacts_dir / "submissions/registry.json"
        if registry.exists():
            records = json.loads(registry.read_text(encoding="utf-8")).get("submissions", [])
            for entry in records:
                if entry.get("status") in {"SCORED", "SUBMITTED_PENDING"} and not entry.get("dispatch_intent_id"):
                    legacy_entries.append(entry)
        for entry in legacy_entries:
            prediction_path = entry.get("candidate_path") or entry.get("file_name") or entry.get("archive_path")
            if prediction_path:
                cand_p = Path(prediction_path)
                if not cand_p.is_absolute():
                    cand_p = (self.project.root / cand_p).resolve()
                prediction_path = str(cand_p)
            payload_hash = entry.get("file_sha256") or entry.get("sha256") or entry.get("payload_sha256")
            if payload_hash:
                payloads.append(payload_hash)
            if not prediction_path or not Path(prediction_path).is_file():
                raise SubmissionGateError("HISTORY_INCOMPLETE", "Materialize/reconcile legacy submission predictions before another send.")
            refs.append(dict(id=str(entry.get("id") or entry.get("ref")), path=prediction_path, source="dispatched", exp_id=entry.get("exp_id"), provider_ref=entry.get("ref")))
        return events, refs, payloads, digest({"events": events, "legacy": legacy_entries})

    def _candidate_model_binding(self, exp_id, predictions, evidence):
        """Rebuild the source model closure and subject from sealed run evidence."""
        from harness.model_assets.lineage import (
            CandidateSubject,
            evaluate_candidate_model_policy,
            model_policy_digest,
            resolve_candidate_model_closure,
            semantic_candidate_prediction_hash,
        )

        run_dir = self.project.artifacts_dir / exp_id
        source = dict(evidence["manifest"])
        source["exp_id"] = exp_id
        source["source_manifest_digest"] = sha256(run_dir / "artifact_manifest.json")
        lock_path = run_dir / "model_lock.json"
        if lock_path.is_file():
            source["model_lock"] = json.loads(lock_path.read_text(encoding="utf-8"))
            source["model_lock_path"] = str(lock_path)
        receipt_path = run_dir / "model_policy_receipt.json"
        if receipt_path.is_file():
            source["model_policy_receipt"] = json.loads(receipt_path.read_text(encoding="utf-8"))
            source["model_policy_receipt_path"] = str(receipt_path)

        recipe = {"mode": "run", "source_ids": [exp_id]}
        closure = resolve_candidate_model_closure([source], recipe)
        required = str(self.spec.model_governance_config.get("mode", "legacy")).strip().lower() == "required"
        closure.governance_required = closure.governance_required or required
        assessment = evaluate_candidate_model_policy(closure, self.spec.competition_rules)
        if required and not closure.verified:
            raise SubmissionGateError(
                "MODEL_LINEAGE_UNVERIFIED",
                "; ".join(closure.reasons) or "Required model lineage is not verified.",
            )
        if not assessment.eligible:
            code = assessment.failure_code or "MODEL_POLICY_VIOLATION"
            if code == "MODEL_LINEAGE_UNVERIFIED":
                code = "MODEL_LINEAGE_UNVERIFIED"
            else:
                code = "MODEL_POLICY_VIOLATION"
            raise SubmissionGateError(code, "; ".join(assessment.reasons))

        policy_digest = model_policy_digest(
            self.spec.competition_rules, self.spec.model_governance_config
        )
        subject = CandidateSubject(
            task_id=str(self.spec.metadata.get("id") or self.spec.metadata.get("name") or "task"),
            recipe=recipe,
            source_manifest_digests=closure.source_manifest_digests,
            model_lock_digests=closure.model_lock_digests,
            semantic_prediction_hash=semantic_candidate_prediction_hash(
                pd.read_csv(predictions), self.spec
            ),
            model_policy_digest=policy_digest,
            model_lineage_digest=closure.model_lineage_digest,
        )
        return {
            "candidate_subject": subject.to_dict(),
            "candidate_subject_digest": subject.candidate_subject_digest,
            "model_lock_digest": closure.model_lock_digest,
            "model_lineage_digest": closure.model_lineage_digest,
            "model_policy_digest": policy_digest,
            "model_compliance_status": assessment.status,
            "model_compliance_eligible": assessment.eligible,
            "governance_required": required or closure.governance_required,
            "assessment": assessment,
        }

    def _validate_preflight_model_binding(self, receipt, model_binding):
        from harness.candidate_preflight import validate_incumbent_file

        try:
            validate_incumbent_file(self.project.root, receipt)
        except (OSError, ValueError) as exc:
            raise SubmissionGateError("PREFLIGHT_INCUMBENT_MISMATCH", str(exc)) from exc
        version = receipt.get("schema_version", 1)
        if version < 3:
            if model_binding["governance_required"]:
                raise SubmissionGateError(
                    "PREFLIGHT_MODEL_BINDING_REQUIRED",
                    "A v1/v2 receipt cannot satisfy required candidate model bindings; rerun preflight.",
                )
            return
        if receipt.get("candidate_subject_digest") != model_binding["candidate_subject_digest"]:
            raise SubmissionGateError("PREFLIGHT_SUBJECT_MISMATCH")
        if receipt.get("model_lock_digest") != model_binding["model_lock_digest"]:
            raise SubmissionGateError("PREFLIGHT_MODEL_LOCK_MISMATCH")
        if receipt.get("model_policy_digest") != model_binding["model_policy_digest"]:
            raise SubmissionGateError("PREFLIGHT_MODEL_POLICY_MISMATCH")
        if receipt.get("model_compliance_status") != model_binding["model_compliance_status"]:
            raise SubmissionGateError("PREFLIGHT_MODEL_COMPLIANCE_MISMATCH")
        if model_binding["governance_required"] and receipt.get("model_compliance_status") != "eligible":
            raise SubmissionGateError("MODEL_COMPLIANCE_REQUIRED")

    def _resolve_payload(self, file_name, exp_id=None, user_approved=False, preflight_id=None):
        path = Path(file_name)
        path = (self.project.root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_file():
            raise SubmissionGateError("PAYLOAD_MISSING")
        registry_path = self.project.artifacts_dir / "submissions/registry.json"
        entries = json.loads(registry_path.read_text(encoding="utf-8")).get("submissions", []) if registry_path.exists() else []
        matches = [e for e in entries if e.get("archive_path") and Path(e["archive_path"]).resolve() == path]
        if not exp_id and matches:
            exp_id = matches[-1]["exp_id"]
        if not exp_id:
            raise SubmissionGateError("EXPERIMENT_EVIDENCE_REQUIRED", "A submission file must be bound to a validated run or candidate manifest.")
        run_dir = (self.project.artifacts_dir / exp_id).resolve()
        run_dir.relative_to(self.project.artifacts_dir.resolve())
        cfg_path = run_dir / "run_config.yaml"
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        partition = cfg.get("validation", {}).get("partition", "oof")
        evidence = resolve_evidence(dict(kind="full_run", id=exp_id, partition=partition), project=self.project, task_spec=self.spec, plugin=self.plugin)
        predictions = run_dir / "test_predictions.csv"
        manifest = evidence["manifest"]
        if (predictions.name not in manifest["files"] or not predictions.is_file()
                or manifest.get("prediction_splits", {}).get(predictions.name) != "test"):
            raise SubmissionGateError("TEST_EVIDENCE_REQUIRED")
        # Bind the actual file to plugin-built output from sealed test predictions.
        with tempfile.TemporaryDirectory(prefix="aih-payload-") as staging:
            built = self.plugin.build_submission(self.context, pd.read_csv(predictions), Path(staging) / path.name)
            built = Path(built or Path(staging) / path.name)
            self.plugin.validate_submission(self.context, built)
            if sha256(built) != sha256(path):
                raise SubmissionGateError("PAYLOAD_EVIDENCE_MISMATCH")
        self.plugin.validate_submission(self.context, path)
        model_binding = self._candidate_model_binding(exp_id, predictions, evidence)
        return path, exp_id, predictions, evidence, model_binding

    def evaluate(self, competition, file_name, *, exp_id=None, rule_id=None, user_approved=False,
                 approval_id=None, kernel=None, kernel_version=None, quota=None, max_spearman=None, provider_refs=None,
                 preflight_id=None, kernel_client=None, _include_model_binding=False):
        script_guard = enforce_dispatch_script_guard(self.project.root)
        if script_guard["status"] == "blocked":
            sample = script_guard["findings"][0]
            raise SubmissionGateError("DISPATCH_BACKDOOR_DETECTED", f"{sample['path']}:{sample['line']} ({sample['pattern']})")
        declared_competition = self.spec.metadata.get("competition") or self.spec.metadata.get("competition_slug")
        if isinstance(declared_competition, dict):
            declared_competition = declared_competition.get("slug")
        if declared_competition and declared_competition != competition:
            raise SubmissionGateError("COMPETITION_MISMATCH")
        policy = resolve_research_policy(self.project, self.spec)
        threshold = policy.max_spearman if max_spearman is None else float(max_spearman)
        if not 0 < threshold <= policy.max_spearman:
            raise SubmissionGateError("POLICY_WEAKENING", "Outbound Spearman flags may strengthen the active policy only.")
        blocker = StagnationController(self.project).check_action("dispatch")
        from harness.macro_research import enforce_retrospective
        enforce_retrospective(self.project)
        if blocker:
            raise SubmissionGateError(blocker["code"], blocker["message"])
        state_path = self.project.artifacts_dir / "competition_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            gates = state.get("gates", {})
            if gates.get("freeze_locked") or gates.get("finalized"):
                raise SubmissionGateError("COMPETITION_FROZEN")
        kernel_binding = None
        if kernel or kernel_version:
            # A same-named local file proves nothing about a kernel version; the
            # gate fetches that version's output and checks those bytes instead.
            from harness.kernel_output_binding import bind_kernel_output
            kernel_binding = bind_kernel_output(self.project.root, kernel_client, kernel=kernel,
                                                kernel_version=kernel_version, file_name=file_name)
            file_name = kernel_binding["path"]
        path, exp_id, predictions, evidence, model_binding = self._resolve_payload(file_name, exp_id=exp_id, user_approved=user_approved, preflight_id=preflight_id)
        preflight_receipt = None
        if preflight_id:
            from harness.candidate_preflight import load_preflight_receipt
            preflight_receipt = load_preflight_receipt(self.project.root, preflight_id)
            if not preflight_receipt:
                raise SubmissionGateError("PREFLIGHT_RECEIPT_NOT_FOUND", f"Preflight receipt {preflight_id} not found.")
            if preflight_receipt.get("schema_version", 1) < 3 and preflight_receipt.get("candidate", {}).get("sha256") != sha256(path):
                raise SubmissionGateError("PREFLIGHT_PAYLOAD_MISMATCH", "Candidate file hash does not match cited preflight receipt.")
            if not exp_id:
                raise SubmissionGateError("EXPERIMENT_EVIDENCE_REQUIRED")
        from harness.citation_audit import enforce_citation_admission
        cfg = evidence.get("cfg") or {}
        citation_dependencies = list(cfg.get("citation_dependencies") or [])
        citation_dependencies.extend((cfg.get("research") or {}).get("citation_dependencies") or [])
        citation_dependencies.extend((cfg.get("grounding") or {}).get("citation_dependencies") or [])
        citation_claims = list(cfg.get("citation_claims") or [])
        citation_claims.extend((cfg.get("research") or {}).get("citation_claims") or [])
        citation_claims.extend((cfg.get("grounding") or {}).get("citation_claims") or [])
        if preflight_receipt:
            citation_dependencies.extend(preflight_receipt.get("citation_dependencies") or [])
            citation_claims.extend(preflight_receipt.get("citation_claims") or [])
        grounding = cfg.get("grounding") or {}
        if grounding.get("source_type") == "kaggle_discussion":
            citation_dependencies.extend(grounding.get("audit_receipts") or [])
        citation_dependencies = list(dict.fromkeys(citation_dependencies))
        citation_admission = enforce_citation_admission(
            self.project.root, {"grounding": grounding, "research": cfg.get("research") or {},
                                "citation_dependencies": citation_dependencies,
                                "citation_claims": citation_claims}, action="submission")
        if citation_admission.get("admission") not in {"allowed", "not_applicable"}:
            raise SubmissionGateError("CITATION_ADMISSION_BLOCKED", str(citation_admission.get("reason")))
        events, refs, payload_hashes, history_hash = self._history(competition)
        known_refs = {str(r["provider_ref"]) for r in refs if r.get("provider_ref") is not None}
        from harness.reconciliation import _load_acknowledged_refs
        known_refs.update(_load_acknowledged_refs(self.project.root))
        if provider_refs is not None and set(provider_refs) - known_refs:
            raise SubmissionGateError("HISTORY_INCOMPLETE", "Provider submissions are missing local prediction snapshots; reconcile them before sending.")
        if quota and quota.get("limited_by_total") and type(quota.get("num_total")) is int and quota["num_total"] > len(known_refs):
            raise SubmissionGateError("HISTORY_INCOMPLETE", "The provider reports more submissions than the verified local history.")
        payload_hash = sha256(path)
        if payload_hash in payload_hashes:
            raise SubmissionGateError("DUPLICATE_PAYLOAD")
        diversity = evaluate_submission_candidate(predictions, refs, spec=self.spec, threshold=threshold)
        if any(r["reference_prediction_sha256"] == diversity["candidate_prediction_sha256"] for r in diversity["comparisons"]):
            raise SubmissionGateError("SEMANTIC_DUPLICATE")
        if diversity["status"] == "inconclusive" or (refs and diversity["status"] == "not_applicable"):
            raise SubmissionGateError("DIVERSITY_INCONCLUSIVE")
        evaluation_ids, reasons = [], []
        if refs:
            rule_id = rule_id or evidence["cfg"].get("research", {}).get("decision_rule_id")
            if not rule_id:
                raise SubmissionGateError("PROMOTION_EVIDENCE_REQUIRED", "A verified supported decision evaluation is required; approval and preflight do not substitute.")
            else:
                registration = load_registration(self.project, rule_id)
                evaluation = evaluate_decision_rule(registration["rule"], evidence["reference"], project=self.project,
                                                   task_spec=self.spec, plugin=self.plugin, registration=registration)
                if evaluation["outcome"] != "supported":
                    raise SubmissionGateError("PROMOTION_RULE_NOT_SATISFIED", ", ".join(evaluation["reason_codes"]))
                # The control must be the current verified incumbent, not an obsolete anchor.
                states = StagnationController(self.project).reconcile_results()
                state = states.get(evaluation["comparison_identity_sha256"])
                control_id = registration["rule"]["control"]["id"]
                prior_exp_ids = {r["exp_id"] for r in refs}
                if control_id not in prior_exp_ids:
                    raise SubmissionGateError("INCUMBENT_COMPARISON_REQUIRED")
                prior_evidence = []
                for prior_exp in sorted(prior_exp_ids):
                    if not prior_exp:
                        raise SubmissionGateError("HISTORY_INCOMPLETE", "A historical submission has no sealed experiment binding.")
                    prior = resolve_evidence({"kind": "full_run", "id": prior_exp, "partition": evidence["reference"]["partition"]},
                        project=self.project, task_spec=self.spec, plugin=self.plugin)
                    if prior["identity"] != evidence["identity"]:
                        raise SubmissionGateError("INCUMBENT_COMPARISON_REQUIRED", "Prior submissions need comparable validation evidence.")
                    prior_evidence.append((prior["score"] if self.spec.direction == "maximize" else -prior["score"], prior_exp))
                best_prior_score = max(value for value, _ in prior_evidence)
                if control_id not in {prior_exp for value, prior_exp in prior_evidence if value == best_prior_score}:
                    raise SubmissionGateError("INCUMBENT_COMPARISON_REQUIRED", "The predeclared control is worse than the submitted incumbent.")
                if state and state["incumbent_evidence_ref"]["id"] not in {control_id, exp_id}:
                    raise SubmissionGateError("INCUMBENT_COMPARISON_REQUIRED")
                evaluation_ids.append(evaluation["evaluation_id"])
            if diversity["status"] == "near_duplicate":
                if not rule_id:
                    raise SubmissionGateError("INDEPENDENT_CONFIRMATION_REQUIRED", "Near-duplicate candidate requires independent confirmation / decision rule.")
                near_ids = {r["reference_id"] for r in diversity["comparisons"] if r["status"] == "near_duplicate"}
                nearest_exp_ids = {r["exp_id"] for r in refs if r["id"] in near_ids}
                if not evaluation["independent_confirmation"] or nearest_exp_ids - {control_id}:
                    raise SubmissionGateError("INDEPENDENT_CONFIRMATION_REQUIRED")
        else:
            # Initial dispatch is allowed only for the explicitly configured
            # baseline anchor; approval/preflight alone cannot turn any run
            # into a first candidate.
            self._require_initial_baseline(exp_id)
        if preflight_receipt:
            self._validate_preflight_model_binding(preflight_receipt, model_binding)
        subject = digest(dict(competition=competition, payload_sha256=payload_hash, exp_id=exp_id))
        approval = None
        if approval_id:
            if not approval_id.startswith("approval-") or not approval_id[9:].isalnum():
                raise SubmissionGateError("INVALID_APPROVAL")
            approval = json.loads((self.directory / (approval_id + ".json")).read_text(encoding="utf-8"))
            if approval["subject_sha256"] != subject or approval["action"] != "dispatch":
                raise SubmissionGateError("APPROVAL_BINDING_MISMATCH")
        elif user_approved:
            approval = dict(id="approval-" + uuid.uuid4().hex, action="dispatch", subject_sha256=subject,
                            actor=getpass.getuser(), time=utc_now())
            atomic_write_json(self.directory / (approval["id"] + ".json"), approval)
        else:
            reasons.append("DISPATCH_APPROVAL_REQUIRED")
        latest = _intent_states(events, competition)
        today = datetime.now(timezone.utc).date().isoformat()
        pending = sum(e["event"] in {"prepared", "sending", "unknown"} for e in latest.values())
        sent_today = sum(e["event"] in {"submitted", "reconciled"} and e["timestamp"].startswith(today) for e in latest.values())
        quota_snapshot = None
        if quota and type(quota.get("daily_quota")) is int and type(quota.get("num_today")) is int:
            limit, used, source = quota["daily_quota"], max(quota["num_today"], sent_today), "provider"
            if quota.get("limited_by_total") or quota.get("has_remaining_quota") is False:
                reasons.append("QUOTA_EXHAUSTED")
        else:
            quota_path = self.project.root / ".ai-harness/policies/submission_quota.json"
            local = json.loads(quota_path.read_text(encoding="utf-8")) if quota_path.exists() else {}
            if local.get("competition") != competition or not local.get("history_reconciled") or not local.get("operator_approved"):
                reasons.append("QUOTA_UNKNOWN")
                limit, used, source = None, None, None
            else:
                limit, used, source = local.get("daily_limit"), sent_today + int(local.get("external_used_today", 0)), "operator_reconciled_local_cap"
                if local.get("date") != today:
                    reasons.append("QUOTA_UNKNOWN")
        if limit is not None:
            if type(limit) is not int or limit < 1 or used < 0:
                raise SubmissionGateError("INVALID_QUOTA_POLICY")
            quota_snapshot = dict(limit=limit, used=used, reserved=pending, observed_at=utc_now(), source=source)
            if used + pending >= limit:
                reasons.append("QUOTA_EXHAUSTED")
        states = StagnationController(self.project).reconcile_results()
        receipt = dict(schema_version=2, receipt_id="gate-" + uuid.uuid4().hex, phase="dispatch",
            purpose="promotion" if refs else "initial", status="fail" if reasons else "pass", workspace_id=digest(str(self.project.root)),
            task_id=self.spec.metadata.get("id") or self.spec.metadata.get("name", "task"), competition=competition, session_id=None,
            policy_sha256=digest(policy.to_dict()), comparison_identity_sha256=digest(evidence["identity"]),
            payload=dict(kind="kernel_output" if kernel_binding else "file", sha256=payload_hash, bytes=path.stat().st_size,
                         filename=kernel_binding["output_name"] if kernel_binding else path.name,
                         kernel=kernel_binding["record"]["kernel"] if kernel_binding else None,
                         kernel_version=kernel_binding["record"]["kernel_version"] if kernel_binding else None,
                         output_binding=kernel_binding["digest"] if kernel_binding else None),
            prediction_sha256=diversity["candidate_prediction_sha256"], evidence_sha256=evidence["evidence_sha256"],
            decision_evaluation_ids=evaluation_ids, diversity=diversity, history_snapshot_sha256=history_hash, approval=approval,
            stagnation_state_sha256=digest(states), quota_snapshot=quota_snapshot,
            citation_admission=citation_admission, citation_dependencies=citation_dependencies,
            citation_claims=citation_claims,
            checks=dict(integrity="pass", diversity="pass", promotion="pass" if refs else "not_required",
                        approval="pass" if approval else "fail", quota="fail" if any(r.startswith("QUOTA") for r in reasons) else "pass",
                        candidate_subject_binding="pass",
                        model_compliance="pass" if model_binding["model_compliance_status"] == "eligible" else "not_required",
                        model_policy_current="pass"),
            reason_codes=list(dict.fromkeys(reasons)), created_at=utc_now(), expires_at=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
            framework_commit="working-tree")
        validate_document("submission_gate_receipt", receipt, version=2)
        atomic_write_json(self.directory / (receipt["receipt_id"] + ".json"), receipt)
        if _include_model_binding:
            return receipt, path, exp_id, predictions, model_binding
        return receipt, path, exp_id, predictions

    def authorize_dispatch(self, competition, file_name, *, dry_run=False, **options):
        try:
            return self._authorize_dispatch(competition, file_name, dry_run=dry_run, **options)
        except SubmissionGateError as exc:
            # A refusal is evidence too: the next agent must see what was blocked
            # before it considers any route around the gate.
            record_gate_rejection(self.project.root, competition, exc, file_name=file_name, dry_run=dry_run,
                                  exp_id=options.get("exp_id"), kernel=options.get("kernel"),
                                  kernel_version=options.get("kernel_version"))
            raise

    def _authorize_dispatch(self, competition, file_name, *, dry_run=False, **options):
        receipt, path, exp_id, predictions, model_binding = self.evaluate(
            competition, file_name, _include_model_binding=True, **options
        )
        if dry_run:
            return {"receipt": receipt, "dry_run": True}
        if receipt["status"] != "pass":
            raise SubmissionGateError(receipt["reason_codes"][0], receipt=receipt)
        from harness.citation_audit import enforce_citation_admission
        citation_admission = enforce_citation_admission(
            self.project.root,
            {"citation_dependencies": receipt.get("citation_dependencies", []),
             "citation_claims": receipt.get("citation_claims", [])},
            action="submission_dispatch_permit",
        )
        if citation_admission.get("admission") not in {"allowed", "not_applicable"}:
            raise SubmissionGateError("CITATION_ADMISSION_CHANGED", str(citation_admission.get("reason")), receipt=receipt)
        # Content-addressed immutable snapshots outside completed evidence folders.
        stage = self.project.root / ".ai-harness/submission_payloads" / receipt["payload"]["sha256"]
        stage.mkdir(parents=True, exist_ok=True)
        staged_payload, staged_prediction = stage / path.name, stage / "prediction_snapshot.csv"
        if not staged_payload.exists():
            shutil.copyfile(path, staged_payload)
        if not staged_prediction.exists():
            shutil.copyfile(predictions, staged_prediction)
        if sha256(staged_payload) != receipt["payload"]["sha256"] or semantic_prediction_hash(pd.read_csv(staged_prediction), self.spec) != receipt["prediction_sha256"]:
            raise SubmissionGateError("STAGED_PAYLOAD_MISMATCH")
        intent_id = "intent-" + uuid.uuid4().hex
        binding = dict(intent_id=intent_id, receipt_id=receipt["receipt_id"], competition=competition,
                       payload_sha256=receipt["payload"]["sha256"], prediction_sha256=receipt["prediction_sha256"],
                       history_snapshot_sha256=receipt["history_snapshot_sha256"], session_id=None,
                       file_name=str(staged_payload.resolve()), prediction_snapshot=str(staged_prediction.resolve()),
                       prediction_file_sha256=sha256(staged_prediction), exp_id=exp_id, approval_id=receipt["approval"]["id"],
                       candidate_subject_digest=model_binding["candidate_subject_digest"],
                       model_lock_digest=model_binding["model_lock_digest"],
                       model_lineage_digest=model_binding["model_lineage_digest"],
                       model_policy_digest=model_binding["model_policy_digest"],
                       model_compliance_status=model_binding["model_compliance_status"],
                       preflight_id=options.get("preflight_id"),
                       kernel=receipt["payload"]["kernel"], kernel_version=receipt["payload"]["kernel_version"],
                       kernel_output_name=receipt["payload"]["filename"] if receipt["payload"]["kernel"] else None,
                       output_binding=receipt["payload"]["output_binding"])
        with workspace_lock(self.project.root / ".ai-harness"):
            from harness.macro_research import enforce_retrospective
            enforce_retrospective(self.project)
            from harness.reconciliation import reconcile_provider_submissions
            rec = reconcile_provider_submissions(self.project.root, competition)
            if rec.get("status") == "DISCREPANCY_DETECTED":
                unexp = rec["unexplained_submissions"][0]
                raise SubmissionGateError(
                    "UNEXPLAINED_EXTERNAL_DISPATCH",
                    f"Unrecorded external submission detected on provider (Ref: {unexp['ref']}). "
                    "Custom dispatch scripts or raw API calls are strictly prohibited. "
                    "Reconcile with 'ai-harness-agent act --action acknowledge_external_submissions' before dispatching.",
                    receipt=receipt,
                )
            _, _, _, current_hash = self._history(competition)
            if current_hash != receipt["history_snapshot_sha256"]:
                raise SubmissionGateError("HISTORY_CHANGED", "Dispatch history changed; evaluate again.")
            if receipt["purpose"] == "initial":
                self._require_initial_baseline(exp_id)
            if digest(resolve_research_policy(self.project, self.spec).to_dict()) != receipt["policy_sha256"]:
                raise SubmissionGateError("POLICY_CHANGED")
            from harness.model_assets.lineage import model_policy_digest
            current_spec = load_active_task_spec(self.project.task_config_path)
            if model_policy_digest(
                current_spec.competition_rules, current_spec.model_governance_config
            ) != model_binding["model_policy_digest"]:
                raise SubmissionGateError("MODEL_POLICY_CHANGED")
            _, _, _, _, current_model_binding = self._resolve_payload(
                path, exp_id=exp_id, user_approved=True, preflight_id=options.get("preflight_id")
            )
            if any(
                current_model_binding[key] != model_binding[key]
                for key in (
                    "candidate_subject_digest",
                    "model_lock_digest",
                    "model_lineage_digest",
                    "model_policy_digest",
                    "model_compliance_status",
                )
            ):
                raise SubmissionGateError("MODEL_SUBJECT_CHANGED")
            if options.get("preflight_id"):
                from harness.candidate_preflight import load_preflight_receipt

                current_preflight = load_preflight_receipt(
                    self.project.root, options["preflight_id"]
                )
                if not current_preflight:
                    raise SubmissionGateError("PREFLIGHT_RECEIPT_NOT_FOUND")
                self._validate_preflight_model_binding(current_preflight, current_model_binding)
            if digest(StagnationController(self.project).reconcile_results()) != receipt["stagnation_state_sha256"]:
                raise SubmissionGateError("STAGNATION_STATE_CHANGED")
            state_path = self.project.artifacts_dir / "competition_state.json"
            if state_path.is_file():
                gates = json.loads(state_path.read_text(encoding="utf-8")).get("gates", {})
                if gates.get("freeze_locked") or gates.get("finalized"):
                    raise SubmissionGateError("COMPETITION_FROZEN")
            latest = _intent_states(read_submission_events(self.project.root), competition)
            for old_id in latest:
                old = json.loads((self.project.root / ".ai-harness/submission_intents" / (old_id + ".json")).read_text())
                if old["approval_id"] == binding["approval_id"]:
                    raise SubmissionGateError("APPROVAL_ALREADY_USED")
            atomic_write_json(self.project.root / ".ai-harness/submission_intents" / (intent_id + ".json"), binding)
            self._event(binding, "prepared")
            self._event(binding, "sending")
        token = uuid.uuid4().hex
        _PERMITS[token] = {**binding, "deadline": time.monotonic() + 300}
        return {"receipt": receipt, "intent": binding, "permit": DispatchPermit(_ISSUER, token)}

    def _event(self, intent, event, *, provider_ref=None, error_code=None):
        return append_dispatch_event(self.project.root, dict(schema_version=1, event_id="event-" + uuid.uuid4().hex,
            intent_id=intent["intent_id"], event=event, payload_sha256=intent["payload_sha256"], prediction_sha256=intent["prediction_sha256"],
            history_snapshot_sha256=intent["history_snapshot_sha256"], competition=intent["competition"], session_id=intent["session_id"],
            receipt_id=intent["receipt_id"], timestamp=utc_now(), provider_ref=provider_ref, error_code=error_code))

    def finish_submission_intent(self, authorization, *, provider_ref=None, error=None):
        _PERMITS.pop(authorization["permit"]._token, None)
        intent = authorization["intent"]
        if isinstance(error, SubmissionGateError):
            return self._event(intent, "failed", error_code=error.code)
        if error is not None or provider_ref is None:
            # A transport exception or missing ref is not evidence of rejection.
            return self._event(intent, "unknown", error_code=type(error).__name__ if error else "MISSING_PROVIDER_REF")
        event = self._event(intent, "submitted", provider_ref=provider_ref)
        from harness.submission_manager import SubmissionManager
        registry_path = self.project.artifacts_dir / "submissions/registry.json"
        if registry_path.exists():
            manager = SubmissionManager(project_root=self.project.root)
            for entry in manager.submissions.values():
                if entry.exp_id == intent["exp_id"] and entry.payload_sha256 == intent["payload_sha256"]:
                    entry.dispatch_intent_id = intent["intent_id"]
                    entry.gate_receipt_id = intent["receipt_id"]
                    entry.approval_id = intent["approval_id"]
                    entry.status = "SUBMITTED_PENDING"
            manager.save()
        return event

    def reconcile_submission_intent(self, intent_id, *, client, provider_ref):
        if not intent_id.startswith("intent-") or not intent_id[7:].isalnum():
            raise SubmissionGateError("INVALID_INTENT")
        intent = json.loads((self.project.root / ".ai-harness/submission_intents" / (intent_id + ".json")).read_text())
        matches = [s for s in client.list_submissions(intent["competition"]) if str(s.ref) == str(provider_ref)]
        # The outbound request carries an unpredictable durable intent marker.
        # A filename or manually supplied score alone never identifies that request.
        expected_name = intent.get("kernel_output_name") or Path(intent["file_name"]).name
        if (not matches or getattr(matches[0], "file_name", None) != expected_name or
            "[aih:" + intent_id + "]" not in str(getattr(matches[0], "description", ""))):
            raise SubmissionGateError("RECONCILIATION_UNVERIFIED")
        with workspace_lock(self.project.root / ".ai-harness"):
            states = _intent_states(read_submission_events(self.project.root), intent["competition"])
            if states.get(intent_id, {}).get("event") not in {"unknown", "sending", "submitted", "reconciled"}:
                raise SubmissionGateError("INVALID_RECONCILIATION_STATE")
            return self._event(intent, "reconciled", provider_ref=provider_ref)

    def resolve_official_score(self, intent_id, *, client, provider_ref, partition="public"):
        if partition not in {"public", "private"}:
            raise SubmissionGateError("INVALID_SCORE_PARTITION")
        self.reconcile_submission_intent(intent_id, client=client, provider_ref=provider_ref)
        intent = json.loads((self.project.root / ".ai-harness/submission_intents" / (intent_id + ".json")).read_text())
        submission = next(s for s in client.list_submissions(intent["competition"]) if str(s.ref) == str(provider_ref))
        score = getattr(submission, partition + "_score", None)
        import math
        if "complete" not in str(getattr(submission, "status", "")).lower() or score is None or not math.isfinite(float(score)):
            raise SubmissionGateError("OFFICIAL_SCORE_NOT_TERMINAL")
        observation = dict(observation_id="official-" + uuid.uuid4().hex, intent_id=intent_id,
            competition=intent["competition"], provider_ref=str(provider_ref), partition=partition,
            metric=self.spec.primary_metric, score=float(score), retrieved_at=utc_now(), source="provider_api",
            payload_sha256=intent["payload_sha256"], prediction_sha256=intent["prediction_sha256"],
            raw_response_sha256=digest({"status": str(submission.status), "score": score, "description": submission.description}))
        atomic_write_json(self.directory / (observation["observation_id"] + ".json"), observation)
        return observation
