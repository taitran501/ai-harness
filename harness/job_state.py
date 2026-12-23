"""Durable worker-side updates for jobs that outlive the dashboard process."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any, Dict, Optional

from harness.project import HarnessProject

JOB_ID_PATTERN = re.compile(r"^job_[A-Za-z0-9_.-]{1,180}$")
WORKER_STATUS_VALUES = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"}

# Provider statuses meaning "the local monitor lost contact with the remote
# kernel", not "the kernel ended". A job in one of these keeps status RUNNING:
# the kernel is still alive on the provider and its output must later be
# imported through the verified path, never pulled by hand.
POLL_LOST_PROVIDER_STATUSES = {"AUTH_ERROR", "POLL_LOST"}


def polling_lost_message(job_id: str, remote_id: Optional[str], provider_status: str) -> str:
    """Operator guidance for a job whose remote kernel outlived local polling."""
    kernel = f"`{remote_id}`" if remote_id else "the remote kernel"
    if str(provider_status).upper() == "AUTH_ERROR":
        cause = (
            "Kaggle rejected the local credentials (expired or revoked token) "
            "while polling"
        )
        fix = (
            "Re-authenticate the Kaggle CLI (`kaggle auth login`, or refresh "
            "~/.kaggle credentials), then "
        )
    else:
        cause = "Local status polling stopped before Kaggle reported a terminal state for"
        fix = "Check connectivity, then "
    return (
        f"{cause} {kernel}. The kernel keeps running on Kaggle and this job stays "
        f"RUNNING. {fix}run `ai-harness-agent act --action wait_cloud_job "
        f"--job-id {job_id}`: polling resumes and outputs are imported through the "
        "verified identity path. Do not download kernel outputs manually or write "
        "into .ai-harness/artifacts."
    )


def worker_state_path(project: HarnessProject, job_id: str) -> Path:
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError(
            f"Job ID contains unsupported characters: {job_id!r}. "
            f"Expected pattern: {JOB_ID_PATTERN.pattern} "
            "(e.g. 'job_exp001_full', 'job_exp002-smoke-0')."
        )
    return project.artifacts_dir / "jobs" / f"{job_id}.worker.json"


def update_worker_state(
    project_root: Path | str,
    job_id: str,
    *,
    status: str = "RUNNING",
    provider_status: Optional[str] = None,
    remote_id: Optional[str] = None,
    result_metrics: Optional[Dict[str, Any]] = None,
    artifact_paths: Optional[list[str]] = None,
    error_message: Optional[str] = None,
    exp_id: Optional[str] = None,
    config_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically merge a worker update so dashboard restarts retain job progress."""
    normalized_status = status.upper()
    if normalized_status not in WORKER_STATUS_VALUES:
        raise ValueError(f"Unsupported worker job status: {status}")
    project = HarnessProject.discover(project_root)
    path = worker_state_path(project, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    from harness.state_store import transaction
    with transaction(path) as value:
        value.update({
            "job_id": job_id,
            "task_id": project.manifest.get("task_id") or project.plugin_id or "task",
            "status": normalized_status,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        })
        if provider_status is not None:
            value["provider_status"] = str(provider_status).upper()
        if remote_id is not None:
            value["remote_id"] = remote_id
        if result_metrics is not None:
            value["result_metrics"] = result_metrics
        if artifact_paths is not None:
            value["artifact_paths"] = artifact_paths
        if error_message is not None:
            value["error_message"] = error_message
        if exp_id is not None:
            value["exp_id"] = exp_id
        if config_sha256 is not None:
            value["config_sha256"] = config_sha256
    return value
