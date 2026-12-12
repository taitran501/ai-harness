"""Submission preparation, preservation, and external score recording.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

from harness.bridge_common import ActionObservation


class SubmissionsActionsMixin:
    def _handle_prepare_submission(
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
        best_cand = pool.get("overall_best") or {}
        default_exp = (
            best_cand.get("id")
            or self.comp_state.state["gates"].get("baseline_exp_id")
            or "baseline"
        )
        exp_id = params.get("exp_id", default_exp)
        cand_csv = params.get("candidate_csv")
        if not cand_csv:
            default_cand = self.artifacts_dir / exp_id / "test_predictions.csv"
            if default_cand.is_file():
                cand_csv = str(default_cand)
            else:
                raise ValueError(
                    f"Action 'prepare_submission' requires 'candidate_csv' or existing 'test_predictions.csv' in {self.artifacts_dir / exp_id}."
                )
        cand_path = Path(cand_csv)
        if not cand_path.is_absolute():
            cand_path = self.project_root / cand_path

        from harness.artifacts import validate_test_prediction

        validate_test_prediction(
            cand_path,
            task_spec=self.task_spec,
            plugin=self.task_plugin,
            project_root=self.project_root,
        )
        # Anti-bypass submission guards: dedup, MMES, significance. The
        # agent drives submission through this bridge action; the standalone
        # audit gate CLI is not on this path, so enforce the core checks here.
        guard_evidence = self._guard_submission(cand_path, exp_id, sub_mgr)
        capabilities = self.task_plugin.capabilities()
        if not capabilities.get("submission_builder") or not capabilities.get(
            "submission_validator"
        ):
            raise ValueError("Task plugin must implement submission hooks")
        sub_spec = getattr(self.task_spec, "submission_spec", None) or self.comp_state.spec.get("submission_spec", {})
        file_name = sub_spec.get("file_name", "submission.csv") if isinstance(sub_spec, dict) else "submission.csv"
        entry = sub_mgr.register_plugin_submission(
            exp_id=exp_id,
            candidate_csv=cand_path,
            plugin=self.task_plugin,
            plugin_context=self.plugin_context,
            file_name=file_name,
            notes=params.get("notes", ""),
        )
        # Packaging is not an external submission; confirmed sends consume quota.
        plugin_label = self.project.plugin_id or "default"
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Built and validated task submission '{entry.id}' with plugin '{plugin_label}'.",
            artifact_path=entry.archive_path,
            data={**asdict(entry), "submission_guards": guard_evidence},
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_preserve_submission(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        file_param = params.get("file")
        if not file_param:
            raise ValueError("Action 'preserve_submission' requires 'file' parameter.")
        notes = params.get("notes", "")
        reported_score = params.get("score")
        reported_partition = params.get("partition")

        entry = sub_mgr.preserve_file_submission(
            file_path=file_param,
            notes=notes,
            reported_score=reported_score,
            reported_partition=reported_partition,
        )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Preserved submission artifact '{entry.id}' (unverified safekeeping only).",
            artifact_path=entry.archive_path,
            data={
                "submission_id": entry.id,
                "archive_path": entry.archive_path,
                "sha256": entry.payload_sha256,
                "receipt_path": entry.receipt_path,
                "dispatch_authorized": False,
                "status": entry.status,
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_record_external_score(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        sub_id = params.get("sub_id")
        if not sub_id:
            raise ValueError(
                "Parameter 'sub_id' is required for 'record_external_score'."
            )
        if params.get("provider_ref"):
            from harness.kaggle_compat import KaggleClient
            entry = sub_mgr.record_official_observation(sub_id, client=KaggleClient(),
                provider_ref=params["provider_ref"], partition=params.get("split_type", "public"))
        else:
            entry = sub_mgr.record_official_score(
                sub_id=sub_id,
                primary_score=(params["primary_score"] if "primary_score" in params else params.get("score")),
                scores=params.get("scores") or params.get("custom_scores"),
                split_type=params.get("split_type", "public"),
                notes=params.get("notes", ""),
            )
        blockers = (
            [
                "CV vs LB Divergence detected (significant score delta between LB and Local CV)!"
            ]
            if entry.divergence_warning
            else []
        )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Recorded external score for '{sub_id}' (source={entry.official_score_source}): {entry.official_scores} (Divergence={entry.divergence_warning}).",
            new_blockers=blockers,
            data=asdict(entry),
            elapsed_seconds=round(time.time() - t0, 3),
        )
