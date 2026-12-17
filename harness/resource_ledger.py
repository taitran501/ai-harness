"""Durable reservation and exactly-once terminal resource accounting."""

import json
import uuid
from pathlib import Path

from harness.state_store import transaction, workspace_lock

TRAIN = {"run_full_validation"}
PROBE = {"run_smoke_test", "run_probe"}


def _freeze_locked(artifacts_dir) -> bool:
    """Read the freeze gate under the workspace lock so the check is not stale
    while another process is in the middle of freezing/unfreezing."""
    state_path = Path(artifacts_dir) / "competition_state.json"
    if not state_path.is_file():
        return False
    try:
        with workspace_lock(Path(artifacts_dir)):
            data = json.loads(state_path.read_text(encoding="utf-8"))
        return bool(data.get("gates", {}).get("freeze_locked"))
    except (OSError, json.JSONDecodeError):
        return False


def reserve(path, session, action, backend, budget, deadline=None):
    token = uuid.uuid4().hex
    if _freeze_locked(Path(path).parent):
        raise ValueError("Competition is frozen")
    with transaction(path, {"reservations": {}}) as ledger:
        rows = [
            r for r in ledger["reservations"].values() if r["session_id"] == session
        ]
        category = (
            "training"
            if action in TRAIN
            else "probe" if action in PROBE else "candidate"
        )
        limit = (
            budget.get("max_experiments")
            if category == "training"
            else (
                budget.get("max_probes")
                if category == "probe"
                else budget.get("max_candidate_operations")
            )
        )
        if limit is not None and sum(r["category"] == category for r in rows) >= int(
            limit
        ):
            raise ValueError("Resource reservation budget exhausted")
        if (
            backend != "local"
            and budget.get("max_cloud_runs") is not None
            and sum(r["backend"] != "local" for r in rows)
            >= int(budget["max_cloud_runs"])
        ):
            raise ValueError("Cloud reservation budget exhausted")
        if deadline is not None:
            allocated = sum(
                float(r.get("wall_seconds") or r.get("reserved_seconds") or 0)
                for r in rows
            )
            remaining = float(budget["max_wall_seconds"]) - allocated
            if remaining <= 0:
                raise ValueError("Wall-time reservation budget exhausted")
            deadline = min(deadline, remaining)
        ledger["reservations"][token] = {
            "session_id": session,
            "category": category,
            "backend": backend,
            "status": "RESERVED",
            "reserved_seconds": deadline,
            "wall_seconds": None,
            "gpu_hours": None,
        }
    return token, deadline


def terminal(
    path, token, status, wall_seconds, gpu_count=None, allocation_seconds=None
):
    with transaction(path, {"reservations": {}}) as ledger:
        row = ledger["reservations"][token]
        if row["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return False
        row.update(
            status=status,
            wall_seconds=wall_seconds,
            gpu_hours=(
                None
                if gpu_count is None or allocation_seconds is None
                else gpu_count * allocation_seconds / 3600
            ),
            usage_source=(
                "provider_allocation" if gpu_count is not None else "process_wall"
            ),
        )
    return True


def reopen(path, job_id):
    """Reopen the terminal reservation of a reattached cloud job.

    A job wrongly closed as FAILED (local polling lost a still-running remote
    kernel) is reattached once the provider confirms it is alive. Its row is
    set back to RESERVED so the eventual real terminal state records the true
    wall time and GPU usage instead of the truncated failure. Returns the
    number of rows reopened.
    """
    reopened = 0
    with transaction(path, {"reservations": {}}) as ledger:
        for row in ledger["reservations"].values():
            if row.get("job_id") == job_id and row.get("status") in {"FAILED"}:
                row.update(status="RESERVED", wall_seconds=None, gpu_hours=None,
                           reopened=int(row.get("reopened") or 0) + 1)
                reopened += 1
    return reopened
