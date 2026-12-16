"""Cloud job inspection and waiting actions.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from harness.bridge_common import ActionObservation, TypedActionName


class CloudActionsMixin:
    def _handle_inspect_cloud_job_or_wait_cloud_job(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.cloud_job_runner import CloudJobManager

        job_id = params.get("job_id")
        if not job_id:
            raise ValueError(f"Parameter `job_id` is required for `{act}`.")
        manager = CloudJobManager(self.project_root)
        wait_seconds = min(
            3600.0, max(0.0, float(params.get("timeout_seconds", 0)))
        )
        poll_seconds = min(
            30.0, max(0.25, float(params.get("poll_interval", 3)))
        )
        deadline = time.monotonic() + wait_seconds
        job = manager.get_job(str(job_id))
        if not job:
            if "/" in str(job_id) or str(job_id).startswith("kernel-"):
                from harness.templates.kaggle_template import KaggleKernelManager

                slug = str(job_id)
                effective_timeout = wait_seconds if wait_seconds > 0 else 3600.0
                if act == TypedActionName.WAIT_CLOUD_JOB.value:
                    k_res = KaggleKernelManager.wait_for_kernel(
                        exp_id="",
                        kernel_slug=slug,
                        poll_interval=poll_seconds,
                        timeout_seconds=effective_timeout,
                    )
                else:
                    k_res = KaggleKernelManager.get_kernel_status(exp_id="", kernel_slug=slug)

                status = k_res.get("status", "UNKNOWN")
                return ActionObservation(
                    step_index=call.step_index,
                    action=act,
                    status=(
                        "SUCCESS"
                        if status not in {"FAILED", "CANCELLED", "ERROR", "TIMEOUT"}
                        else "FAILED"
                    ),
                    summary=f"Cloud kernel `{slug}` is {status}.",
                    data={"job": {"job_id": slug, "kernel_slug": slug, "provider": "kaggle", "status": status, **k_res}},
                    elapsed_seconds=round(time.time() - t0, 3),
                )
            elif str(job_id).startswith("ap-"):
                from harness.templates.modal_template import ModalAppManager

                app_id = str(job_id)
                effective_timeout = wait_seconds if wait_seconds > 0 else 3600.0
                if act == TypedActionName.WAIT_CLOUD_JOB.value:
                    m_res = ModalAppManager.wait_for_app(
                        app_id=app_id,
                        poll_interval=poll_seconds,
                        timeout_seconds=effective_timeout,
                    )
                else:
                    m_res = ModalAppManager.get_app_status(app_id=app_id)

                status = m_res.get("status", "UNKNOWN")
                return ActionObservation(
                    step_index=call.step_index,
                    action=act,
                    status=(
                        "SUCCESS"
                        if status not in {"FAILED", "CANCELLED", "ERROR", "TIMEOUT"}
                        else "FAILED"
                    ),
                    summary=f"Modal App `{app_id}` is {status}.",
                    data={"job": {"job_id": app_id, "app_id": app_id, "provider": "modal", "status": status, **m_res}},
                    elapsed_seconds=round(time.time() - t0, 3),
                )
            raise ValueError(
                f"Cloud job `{job_id}` was not found in this task workspace."
            )
        while (
            act == TypedActionName.WAIT_CLOUD_JOB.value
            and job.get("status") in {"PENDING", "RUNNING"}
            and time.monotonic() < deadline
        ):
            time.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
            job = manager.get_job(str(job_id)) or job
        artifact_data: Dict[str, Any] = {}
        if job.get("status") == "COMPLETED":
            artifact_dir = self.project_root / str(
                job.get("artifact_dir") or ""
            )
            metrics_file = artifact_dir / "metrics.json"
            if metrics_file.is_file():
                try:
                    artifact_data["metrics"] = json.loads(
                        metrics_file.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    artifact_data["metrics_error"] = (
                        "metrics.json is not valid JSON"
                    )
            artifact_data["artifact_paths"] = (
                [
                    str(path.relative_to(self.project_root)).replace("\\", "/")
                    for path in artifact_dir.iterdir()
                    if path.is_file()
                ]
                if artifact_dir.is_dir()
                else []
            )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status=(
                "SUCCESS"
                if job.get("status") not in {"FAILED", "CANCELLED"}
                else "FAILED"
            ),
            summary=(f"Cloud job `{job_id}` is {job.get('status')}. "
                     f"Artifact identity verified={job.get('artifact_identity_verified', False)}. "
                     f"Validation audit passed={job.get('audit_passed')}."
                     + (" Inspect the job log before using this result." if job.get("audit_passed") is False else "")),
            artifact_path=job.get("artifact_dir"),
            data={"job": job, **artifact_data},
            elapsed_seconds=round(time.time() - t0, 3),
        )
