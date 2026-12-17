"""Bind a code-competition submission to one completed kernel version's output.

A code competition submits a notebook version, not a file. A local file that
shares the output's name proves nothing about what that version produced, so the
gate fetches the output of exactly ``owner/slug/<version>`` itself, keeps the
bytes under ``.ai-harness/kernel_outputs`` and hands them to the normal payload
checks (sealed test predictions, diversity, promotion and approval).
"""
from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path, PurePosixPath

from harness.artifacts import digest, sha256
from harness.decision_rules import utc_now
from harness.io_utils import atomic_write_json
from harness.submission_gate import SubmissionGateError

_SLUG = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_KERNEL = re.compile(rf"^{_SLUG}/{_SLUG}$")
OUTPUT_ROOT = Path(".ai-harness") / "kernel_outputs"


def status_name(response):
    """Normalise a kernel session status (enum, string or dict) to e.g. ``COMPLETE``."""
    status = response.get("status") if isinstance(response, dict) else getattr(response, "status", response)
    name = getattr(status, "name", None) or str(status)
    return name.rsplit(".", 1)[-1].strip().upper()


def _failure_message(response):
    if isinstance(response, dict):
        return response.get("failureMessage") or response.get("failure_message") or ""
    return getattr(response, "failure_message", "") or ""


def _output_name(file_name):
    name = PurePosixPath(str(file_name).replace("\\", "/"))
    if name.is_absolute() or not name.parts or ".." in name.parts or ":" in str(name):
        raise SubmissionGateError(
            "INVALID_KERNEL_OUTPUT_NAME",
            "Pass the output file name the kernel wrote under /kaggle/working, e.g. submission.csv.")
    return str(name)


def bind_kernel_output(project_root, client, *, kernel, kernel_version, file_name):
    """Fetch and record the output of one completed kernel version.

    Returns ``path`` (local copy of the output), ``output_name``, ``record`` and
    ``digest`` (the sha256 of the binding record, stored in the gate receipt).
    """
    if not kernel or not _KERNEL.match(str(kernel)):
        raise SubmissionGateError("KERNEL_VERSION_REQUIRED", "Pass --kernel as owner/kernel-slug.")
    version = str(kernel_version or "").strip()
    if not version.isdigit() or int(version) < 1:
        raise SubmissionGateError(
            "KERNEL_VERSION_REQUIRED",
            "Pass the completed kernel version number reported by the push (e.g. --kernel-version 3).")
    if client is None or not all(hasattr(client, m) for m in ("kernel_session_status", "download_kernel_output")):
        raise SubmissionGateError(
            "UNVERIFIED_KERNEL_OUTPUT",
            "The gate must fetch the kernel version output itself; dispatch with "
            "`ai-harness submission dispatch <competition> <output> --kernel owner/slug --kernel-version N`.")
    output_name = _output_name(file_name)
    ref = f"{kernel}/{version}"
    try:
        response = client.kernel_session_status(ref)
    except Exception as exc:  # noqa: BLE001 - provider errors become a typed refusal
        raise SubmissionGateError("KERNEL_OUTPUT_UNAVAILABLE", f"{ref}: {exc}") from exc
    status = status_name(response)
    if status != "COMPLETE":
        detail = _failure_message(response)
        raise SubmissionGateError(
            "KERNEL_VERSION_NOT_COMPLETE",
            f"{ref} is {status}" + (f" ({detail})" if detail else "") + "; wait for a completed version.")
    root = Path(project_root).resolve()
    owner, slug = str(kernel).split("/")
    version_dir = root / OUTPUT_ROOT / f"{owner}__{slug}" / f"v{version}"
    staging = version_dir / (".download-" + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    try:
        try:
            client.download_kernel_output(ref, str(staging), file_pattern="^" + re.escape(output_name) + "$")
        except Exception as exc:  # noqa: BLE001
            raise SubmissionGateError("KERNEL_OUTPUT_UNAVAILABLE", f"{ref}: {exc}") from exc
        fetched = staging / output_name
        if not fetched.is_file():
            raise SubmissionGateError("KERNEL_OUTPUT_MISSING", f"{ref} has no output named {output_name}.")
        output_sha = sha256(fetched)
        target_dir = version_dir / output_sha
        target = target_dir / PurePosixPath(output_name).name
        if not target.is_file() or sha256(target) != output_sha:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fetched, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    record = dict(schema_version=1, kernel=str(kernel), kernel_version=version, status=status,
                  output_name=output_name, output_sha256=output_sha, bytes=target.stat().st_size,
                  retrieved_at=utc_now(), source="provider_api")
    record_digest = digest(record)
    atomic_write_json(target_dir / f"binding-{record_digest[:16]}.json", record)
    return dict(path=target, output_name=output_name, record=record, digest=record_digest)

