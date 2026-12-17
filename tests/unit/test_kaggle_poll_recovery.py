"""Kaggle polling loss (expired auth, CLI errors) must not orphan a live kernel.

Regression for a real competition session: the Kaggle OAuth token expired
mid-run, status polling returned 403, the worker marked the job FAILED, and
the agent fell back to a hand-written watcher that pulled outputs straight
into ``.ai-harness/artifacts``. These tests pin the harness path instead:
auth failures are classified, the job stays RUNNING, ``wait_cloud_job``
resumes it once auth is fixed, and an already-FAILED job can be reattached
only when Kaggle confirms the kernel is alive or complete.
"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from harness.cloud_job_runner import CloudJob, CloudJobManager
from harness.job_state import update_worker_state
from harness.resource_ledger import reopen, terminal
from harness.templates.kaggle_template import KaggleKernelManager
from tests.fixtures import make_workspace

SLUG = "owner/task-exp900"
STATUS = "harness.templates.kaggle_template.KaggleKernelManager.get_kernel_status"


def _proc(returncode, stdout="", stderr=""):
    return subprocess.CompletedProcess(["kaggle"], returncode, stdout=stdout, stderr=stderr)


class KernelStatusClassificationTests(unittest.TestCase):
    def _status(self, proc, slug=SLUG):
        with patch("harness.templates.kaggle_template.subprocess.run", return_value=proc):
            return KaggleKernelManager.get_kernel_status("exp900", slug)

    def test_rejected_credentials_are_auth_error_not_generic_error(self):
        for stderr in (
            "403 Client Error: Forbidden for url",
            "401 - Unauthorized",
            "Permission denied: access token expired",
            "Could not find kaggle.json. Make sure it's located in ~/.kaggle",
        ):
            with self.subTest(stderr=stderr):
                self.assertEqual(self._status(_proc(1, stderr=stderr))["status"], "AUTH_ERROR")

    def test_transient_failures_stay_generic_error(self):
        for stderr in ("Connection reset by peer", "429 Too Many Requests", "Read timed out"):
            with self.subTest(stderr=stderr):
                self.assertEqual(self._status(_proc(1, stderr=stderr))["status"], "ERROR")

    def test_auth_words_in_a_successful_response_do_not_flip_the_state(self):
        out = 'owner/forbidden-401-kernel has status "KernelWorkerStatus.RUNNING"'
        self.assertEqual(self._status(_proc(0, stdout=out))["status"], "RUNNING")

    def test_unresolvable_username_is_auth_error_not_an_exception(self):
        with patch.object(
            KaggleKernelManager, "get_authenticated_username", side_effect=RuntimeError("no creds")
        ), patch("harness.templates.kaggle_template.subprocess.run") as run:
            result = KaggleKernelManager.get_kernel_status("exp900", "bare-slug")
        self.assertEqual(result["status"], "AUTH_ERROR")
        run.assert_not_called()

    def test_full_slug_does_not_need_the_username(self):
        with patch.object(
            KaggleKernelManager, "get_authenticated_username", side_effect=RuntimeError("no creds")
        ):
            result = self._status(_proc(0, stdout='x has status "running"'))
        self.assertEqual(result["status"], "RUNNING")
        self.assertEqual(result["kernel_slug"], SLUG)


class WaitForKernelAuthTests(unittest.TestCase):
    def _wait(self, statuses):
        with patch.object(KaggleKernelManager, "get_kernel_status", side_effect=statuses) as probe:
            result = KaggleKernelManager.wait_for_kernel(
                "exp900", SLUG, poll_interval=0, timeout_seconds=60
            )
        return result, probe.call_count

    def test_auth_errors_stop_polling_early(self):
        result, calls = self._wait([{"status": "AUTH_ERROR"}] * 20)
        self.assertEqual(result["status"], "AUTH_ERROR")
        self.assertEqual(calls, 3)

    def test_auth_blip_then_recovery_keeps_polling(self):
        statuses = [{"status": "AUTH_ERROR"}, {"status": "AUTH_ERROR"}, {"status": "RUNNING"},
                    {"status": "AUTH_ERROR"}, {"status": "COMPLETED"}]
        result, calls = self._wait(statuses)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(calls, 5)

    def test_transient_errors_keep_the_larger_budget(self):
        result, calls = self._wait([{"status": "ERROR"}] * 20)
        self.assertEqual(result["status"], "ERROR")
        self.assertEqual(calls, 10)


class PollLostJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root, _ = make_workspace(root_path=Path(self.tmp.name))
        self.manager = CloudJobManager(self.root)
        project = self.manager.project
        task_id = project.manifest.get("task_id") or project.plugin_id or "task"
        self.job = CloudJob(
            "job_exp900_full", "kaggle", "configs/exp900.yaml", "exp900",
            status="RUNNING", pid=None, remote_id=SLUG, task_id=task_id,
            config_sha256="sha", auto_audit=False, auto_sync=False,
        )
        self.manager._jobs[self.job.job_id] = self.job
        self.manager._persist_job(self.job)

    def _worker(self, **kwargs):
        update_worker_state(self.root, self.job.job_id, remote_id=SLUG, **kwargs)

    def _saved(self):
        return json.loads(self.manager._job_path(self.job.job_id).read_text(encoding="utf-8"))

    def test_worker_exit_after_auth_loss_keeps_job_running(self):
        self._worker(status="RUNNING", provider_status="AUTH_ERROR", error_message="token expired")
        proc = Mock(pid=1)
        proc.wait.return_value = 3
        self.manager._processes[self.job.job_id] = proc
        self.manager._monitor_process(self.job.job_id, proc, Mock())
        self.assertEqual(self.job.status, "RUNNING")
        self.assertIsNone(self.job.ended_at)
        self.assertEqual(self._saved()["status"], "RUNNING")
        self.assertNotIn(self.job.job_id, self.manager._processes)

    def test_worker_exit_with_real_failure_still_fails(self):
        self._worker(status="FAILED", provider_status="FAILED", error_message="kernel crashed")
        proc = Mock(pid=1)
        proc.wait.return_value = 2
        self.manager._monitor_process(self.job.job_id, proc, Mock())
        self.assertEqual(self.job.status, "FAILED")

    def test_recovery_reports_auth_then_resumes_and_imports_when_completed(self):
        self._worker(status="RUNNING", provider_status="AUTH_ERROR")
        with patch(STATUS, return_value={"status": "AUTH_ERROR"}):
            job = self.manager.get_job(self.job.job_id)
        self.assertEqual(job["status"], "RUNNING")
        self.assertEqual(job["provider_status"], "AUTH_ERROR")
        self.assertIn("kaggle auth login", job["error_message"])
        self.assertIn("--job-id job_exp900_full", job["error_message"])

        # Probes are rate limited while an agent loop calls get_job repeatedly.
        with patch(STATUS) as probe:
            self.manager.get_job(self.job.job_id)
        probe.assert_not_called()

        self.manager._last_remote_probe.clear()
        with patch(STATUS, return_value={"status": "RUNNING"}):
            job = self.manager.get_job(self.job.job_id)
        self.assertEqual(job["provider_status"], "RUNNING")
        self.assertIsNone(job["error_message"])

        self.manager._last_remote_probe.clear()
        with patch(STATUS, return_value={"status": "COMPLETED"}), patch(
            "harness.templates.kaggle_template.KaggleKernelManager.pull_kernel_output",
            return_value={"success": True},
        ) as pull, patch.object(self.manager, "_verify_remote_artifacts"), patch.object(
            self.manager, "_handle_post_run"
        ):
            job = self.manager.get_job(self.job.job_id)
        self.assertEqual(job["status"], "COMPLETED")
        identity = pull.call_args.kwargs["expected_identity"]
        self.assertEqual((identity["job_id"], identity["config_sha256"]), ("job_exp900_full", "sha"))


class ReattachJobTests(PollLostJobTests):
    test_worker_exit_after_auth_loss_keeps_job_running = None
    test_worker_exit_with_real_failure_still_fails = None
    test_recovery_reports_auth_then_resumes_and_imports_when_completed = None

    def _fail(self):
        self._worker(status="FAILED", provider_status="FAILED",
                     error_message="Kaggle kernel ended with status ERROR: 403 Forbidden")
        self.job.status = "FAILED"
        self.job.error_message = "Kaggle kernel ended with status ERROR: 403 Forbidden"
        self.job.ended_at = 1.0
        self.manager._persist_job(self.job)

    def test_provider_confirmed_failure_is_never_reopened(self):
        self._fail()
        for provider in ("FAILED", "CANCELLED"):
            with self.subTest(provider=provider), patch(STATUS, return_value={"status": provider}):
                result = self.manager.reattach_job(self.job.job_id)
            self.assertFalse(result["reattached"])
            self.assertEqual(result["code"], "PROVIDER_TERMINAL")
            self.assertEqual(self._saved()["status"], "FAILED")

    def test_unreadable_provider_changes_nothing(self):
        self._fail()
        with patch(STATUS, return_value={"status": "AUTH_ERROR"}):
            result = self.manager.reattach_job(self.job.job_id)
        self.assertEqual(result["code"], "PROVIDER_AUTH_ERROR")
        self.assertIn("kaggle auth login", result["message"])
        self.assertEqual(self._saved()["status"], "FAILED")

    def test_live_kernel_reopens_with_audit_trail_and_ledger(self):
        self._fail()
        ledger = self.manager.project.artifacts_dir / "resource_ledger.json"
        ledger.write_text(json.dumps({"reservations": {"tok": {
            "session_id": "s", "category": "training", "backend": "kaggle",
            "status": "FAILED", "reserved_seconds": None, "wall_seconds": 12.0,
            "gpu_hours": 0.1, "job_id": self.job.job_id,
        }}}), encoding="utf-8")
        with patch(STATUS, return_value={"status": "RUNNING"}):
            result = self.manager.reattach_job(self.job.job_id)
        self.assertTrue(result["reattached"])
        saved = self._saved()
        self.assertEqual(saved["status"], "RUNNING")
        self.assertIsNone(saved["error_message"])
        self.assertEqual(saved["reattach_history"][0]["previous_status"], "FAILED")
        self.assertIn("403", saved["reattach_history"][0]["previous_error"])
        row = json.loads(ledger.read_text(encoding="utf-8"))["reservations"]["tok"]
        self.assertEqual((row["status"], row["wall_seconds"], row["reopened"]), ("RESERVED", None, 1))
        # The worker FAILED record must not re-fail the reopened job on refresh.
        self.manager._last_remote_probe.clear()
        with patch(STATUS, return_value={"status": "RUNNING"}):
            self.assertEqual(self.manager.get_job(self.job.job_id)["status"], "RUNNING")

    def test_open_verified_and_non_kaggle_jobs_are_refused(self):
        with patch(STATUS) as probe:
            self.assertEqual(self.manager.reattach_job(self.job.job_id)["code"], "ALREADY_ATTACHED")
            self._fail()
            self.job.artifact_identity_verified = True
            self.manager._persist_job(self.job)
            self.assertEqual(self.manager.reattach_job(self.job.job_id)["code"], "NOT_REATTACHABLE")
            self.job.artifact_identity_verified = False
            self.job.backend = "modal"
            self.manager._persist_job(self.job)
            self.assertEqual(self.manager.reattach_job(self.job.job_id)["code"], "REATTACH_UNSUPPORTED")
            self.assertEqual(self.manager.reattach_job("job_missing")["code"], "JOB_NOT_FOUND")
        probe.assert_not_called()


class LedgerReopenTests(unittest.TestCase):
    def test_reopened_row_records_the_real_terminal_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resource_ledger.json"
            path.write_text(json.dumps({"reservations": {
                "a": {"status": "RESERVED", "job_id": "job_x"},
                "b": {"status": "COMPLETED", "job_id": "job_y"},
            }}), encoding="utf-8")
            terminal(path, "a", "FAILED", 10.0)
            self.assertEqual(reopen(path, "job_x"), 1)
            self.assertEqual(reopen(path, "job_y"), 0)
            self.assertTrue(terminal(path, "a", "COMPLETED", 3600.0, gpu_count=1.0, allocation_seconds=3600.0))
            row = json.loads(path.read_text(encoding="utf-8"))["reservations"]["a"]
            self.assertEqual((row["status"], row["wall_seconds"], row["gpu_hours"]), ("COMPLETED", 3600.0, 1.0))


if __name__ == "__main__":
    unittest.main()
