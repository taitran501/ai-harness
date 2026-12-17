"""Cloud job inspection and waiting actions.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from harness.bridge_common import ActionObservation, TypedActionName
from harness.job_state import POLL_LOST_PROVIDER_STATUSES


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _reattach_candidate(job: Dict[str, Any]) -> bool:
    """A FAILED Kaggle job that never imported verified artifacts may have a live kernel."""
    return (
        job.get("status") == "FAILED"
        and job.get("backend") == "kaggle"
        and bool(job.get("remote_id"))
        and not job.get("artifact_identity_verified")
    )


def _reattach_hint(job_id: Any) -> str:
    return (
        " If this failure was lost polling (expired Kaggle auth, CLI errors) and the "
        "kernel may still be running, re-authenticate and run `ai-harness-agent act "
        f"--action wait_cloud_job --job-id {job_id} --reattach`; the provider is "
        "re-checked and a confirmed FAILED/CANCELLED kernel is never reopened."
    )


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
        reattach_result = None
        if _truthy(params.get("reattach")):
            reattach_result = manager.reattach_job(str(job_id))
            if not reattach_result.get("reattached") and reattach_result.get("code") not in {
                "ALREADY_ATTACHED", "JOB_NOT_FOUND",
            }:
                return ActionObservation(
                    step_index=call.step_index,
                    action=act,
                    status="FAILED",
                    summary=(f"Cloud job `{job_id}` was not reattached "
                             f"({reattach_result.get('code')}): {reattach_result.get('message')}"),
                    data={"reattach": reattach_result, "job": manager.get_job(str(job_id))},
                    elapsed_seconds=round(time.time() - t0, 3),
                )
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
                        if status not in {"FAILED", "CANCELLED", "ERROR", "AUTH_ERROR", "TIMEOUT"}
                        else "FAILED"
                    ),
                    summary=(
                        f"Cloud kernel `{slug}` is {status}."
                        + (
                            " Kaggle rejected the credentials; the kernel itself may still be "
                            "running. Run `kaggle auth login`, then repeat this action."
                            if status == "AUTH_ERROR"
                            else ""
                        )
                    ),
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
            and str(job.get("provider_status") or "").upper() != "AUTH_ERROR"
            and time.monotonic() < deadline
        ):
            time.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
            job = manager.get_job(str(job_id)) or job
        poll_lost = (
            job.get("status") in {"PENDING", "RUNNING"}
            and str(job.get("provider_status") or "").upper() in POLL_LOST_PROVIDER_STATUSES
        )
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
            # A poll-lost job is still RUNNING remotely, but this action could
            # not observe it: report FAILED so the operator fixes auth/connectivity.
            status=(
                "FAILED"
                if poll_lost or job.get("status") in {"FAILED", "CANCELLED"}
                else "SUCCESS"
            ),
            summary=(f"Cloud job `{job_id}` is {job.get('status')}"
                     + (f" (provider {job.get('provider_status')})" if poll_lost else "")
                     + ". "
                     + (f"{job.get('error_message')} " if poll_lost and job.get("error_message") else "")
                     + (f"Reattached: {reattach_result.get('message')} " if reattach_result and reattach_result.get("reattached") else "")
                     + f"Artifact identity verified={job.get('artifact_identity_verified', False)}. "
                     f"Validation audit passed={job.get('audit_passed')}."
                     + (" Inspect the job log before using this result." if job.get("audit_passed") is False else "")
                     + (_reattach_hint(job_id) if _reattach_candidate(job) else "")),
            artifact_path=job.get("artifact_dir"),
            data={"job": job, **artifact_data, **({"reattach": reattach_result} if reattach_result else {})},
            elapsed_seconds=round(time.time() - t0, 3),
        )
