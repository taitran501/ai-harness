"""Regression tests for Colab dispatch, transport and probe isolation."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import yaml

from harness.cloud_policy import dataset_fingerprint
from harness.colab_runner import _colab_hf_token, _extract_result, _stage_bundle, run_via_colab
from harness.colab_runtime import _verify_no_token
from harness.colab_secret import generate_key, seal, unseal
from harness.project import HarnessProject
from harness.runner import build_parser, resolve_cli_backend, validate_cloud_probe_boundary
from harness.task_validate import validate_task
from tests.fixtures import make_workspace, task_document


class TestColabRunner(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_colab_job_command_defaults_to_t4_and_preserves_overrides(self):
        from harness.cloud_job_runner import CloudJobManager
        root, _ = make_workspace(root_path=self.root)
        path = root / "configs/exp000.yaml"
        path.write_text("experiment: {id: exp000, branch: baseline}", encoding="utf-8")
        manager = CloudJobManager(root)
        with (
            patch("harness.run_data.resolve_execution_scope", return_value={"complete_selection": True}),
            patch("harness.remote_runtime.resolve_remote_runtime"),
            patch("harness.cloud_policy.provider_preflight",
                  return_value={"cli_installed": True, "authenticated": True}),
            patch("harness.cloud_policy.UploadConsentStore.is_granted", return_value=True),
            patch("harness.cloud_job_runner.subprocess.Popen", return_value=SimpleNamespace(pid=12345)) as popen,
            patch("harness.cloud_job_runner.threading.Thread.start"),
        ):
            for requested, expected in ((None, "T4"), ("L4", "L4"), ("CPU", "CPU")):
                with self.subTest(requested=requested):
                    job = manager.start_job("colab", "configs/exp000.yaml", gpu=requested)
                    popen.call_args.kwargs["stdout"].close()
                    cmd = popen.call_args.args[0]
                    self.assertEqual(cmd[cmd.index("--gpu") + 1], expected)
                    self.assertEqual(job.gpu, expected)

    def test_contract_lock_and_explicit_probe_bounds(self):
        self.assertEqual(resolve_cli_backend(None, "colab", True, False), "colab")
        self.assertEqual(resolve_cli_backend(None, "colab", True, True), "local")
        with self.assertRaisesRegex(ValueError, "Backend lock violation"):
            resolve_cli_backend("kaggle", "colab", True, False)
        parser = build_parser()
        args = parser.parse_args(["--config", "exp.yaml", "--backend", "colab", "--debug", "--fold", "0"])
        self.assertEqual(validate_cloud_probe_boundary(args, {}), {"fold": 0, "sample_limit": 50})
        args.detach = True
        with self.assertRaisesRegex(ValueError, "attached execution"):
            validate_cloud_probe_boundary(args, {})
        args.detach, args.fold = False, None
        with self.assertRaisesRegex(ValueError, "explicit fold"):
            validate_cloud_probe_boundary(args, {})

    def test_bundle_stages_only_selected_code_configs_and_consented_data(self):
        doc = task_document()
        root, config = make_workspace(root_path=self.root / "task", task=doc)
        project = HarnessProject.discover(root, config)
        exp = {"experiment": {"id": "exp001"}, "execution": {"mode": "script", "entrypoint": "fit.py"}}
        (root / "configs/exp001.yaml").write_text(yaml.safe_dump(exp), encoding="utf-8")
        (root / "configs/another.yaml").write_text("other: true", encoding="utf-8")
        (root / ".env").write_text("TEST_SECRET=fixture", encoding="utf-8")
        (root / "fit.py").write_text("pass\n", encoding="utf-8")
        context = {
            "project": project, "config_rel": "configs/exp001.yaml", "base_config_rel": None,
            "cfg": exp, "fingerprint": dataset_fingerprint(project), "task": doc["task"],
            "runtime": {"bundle_files": [], "plugin": {}},
        }
        identity = {"exp_id": "exp001", "job_id": "job_test"}
        stage = self.root / "staging"
        stage.mkdir()
        bundle = _stage_bundle(context, stage, identity, Path("result"), None, "L4")
        with zipfile.ZipFile(bundle) as archive:
            names = set(archive.namelist())
        self.assertTrue({"fit.py", "configs/exp001.yaml", "dataset/train.csv",
                         ".ai-harness/project.yaml", "harness/runner.py", "colab-run.json"} <= names)
        self.assertNotIn(".env", names)
        self.assertNotIn("configs/another.yaml", names)
        self.assertFalse(any(name.endswith(".pyc") for name in names))

        (root / "dataset/train.csv").write_text("id,text,label\n0,changed,0\n", encoding="utf-8")
        stage = self.root / "changed"
        stage.mkdir()
        with self.assertRaisesRegex(ValueError, "changed after upload consent"):
            _stage_bundle(context, stage, identity, Path("result"), None, "L4")

    def test_rejects_unsafe_result_members_before_extraction(self):
        for name in ("../escape", "/escape", "C:/escape", "folder\\escape", "NUL"):
            with self.subTest(name=name):
                archive = self.root / "result.zip"
                with zipfile.ZipFile(archive, "w") as result:
                    result.writestr("artifact_manifest.json", "{}")
                    # ZipInfo construction normalizes backslashes on Windows.
                    member = zipfile.ZipInfo("fixture")
                    member.filename = name
                    result.writestr(member, "bad")
                destination = self.root / "extract"
                with self.assertRaisesRegex(ValueError, "Unsafe Colab artifact"):
                    _extract_result(archive, destination)
                self.assertFalse(destination.exists())

    def test_task_validator_accepts_directory_and_multilabel_columns(self):
        document = task_document(train_path="dataset/")
        document["task"]["execution"] = {"backend": "colab", "locked": True}
        document["task"]["subtasks"] = [{
            "id": "identity", "column_prefix": "identity_", "labels": ["a", "b"],
            "task_type": "multilabel_classification", "primary_metric": "accuracy",
        }]
        root, spec = make_workspace(root_path=self.root / "directory", task=document)
        (root / "dataset/sample_dev.tsv").write_text("id\ttext\n0\tfixture\n", encoding="utf-8")
        report = validate_task(spec, root)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["info"]["train_files"], 1)
        self.assertFalse(any("no target column declared" in warning for warning in report["warnings"]))

    def test_artifact_publication_uses_the_workspace_local_scorer(self):
        root, config = make_workspace(root_path=self.root / "local_scorer")
        (root / "plugin.py").write_text(
            "from harness.plugins import TaskPlugin\n"
            "class LocalScorer(TaskPlugin):\n"
            "    plugin_id = 'workspace_scorer'\n"
            "    def evaluate_predictions(self, context, ground_truth, predictions):\n"
            "        return {'primary_score': 0.5}\n",
            encoding="utf-8",
        )
        project = HarnessProject.discover(root, config)
        self.assertEqual(project.plugin_id, "default")
        context = {
            "project": project, "exp_id": "exp001", "task_id": "fixture-task", "config_sha256": "sha",
            "config_rel": "configs/exp001.yaml", "cfg": {"research": {"decision_rule_id": "fixture-rule"}},
            "fingerprint": {"fingerprint": "data"}, "model_resource_plan": SimpleNamespace(required_sources=[]),
            "runtime": {"core": {"version": "1"}, "plugin": {"id": "default"}},
        }
        with (
            patch("harness.cloud_runner._prepare_remote_run", return_value=context),
            patch("harness.cloud_runner._sync_completed_run", return_value={}),
            patch("harness.decision_rules.prepare_remote_research") as prepare,
            patch("harness.colab_runner._stage_bundle", return_value=Path("staged.zip")),
            patch("harness.colab_runner.shutil.which", return_value="colab"),
            patch("harness.colab_runner._file_sha256", return_value="sha"),
            patch("harness.colab_runner.subprocess.run") as cli,
            patch("harness.colab_runner._extract_result"),
            patch("harness.colab_runner.publish_run_artifacts") as publish,
        ):
            self.assertTrue(run_via_colab("exp001.yaml")["identity_verified"])

        self.assertEqual(publish.call_args.kwargs["plugin"].plugin_id, "workspace_scorer")
        prepare.assert_called_once_with(project, "configs/exp001.yaml", effective_config=context["cfg"])
        self.assertEqual([call.args[0][1] for call in cli.call_args_list],
                         ["new", "upload", "exec", "download", "stop"])

    def test_hf_token_is_encrypted_for_exec_and_cleanup_runs(self):
        project = SimpleNamespace(root=self.root, artifacts_dir=self.root / "artifacts")
        token = "hf_testSecretValue"
        context = {
            "project": project, "exp_id": "exp001", "task_id": "dummy", "config_sha256": "sha",
            "config_rel": "configs/exp001.yaml", "cfg": {},
            "task": {"runtime": {"colab": {"forward_hf_token": True}}},
            "fingerprint": {"fingerprint": "data"}, "model_resource_plan": SimpleNamespace(required_sources=[]),
            "runtime": {"core": {"version": "1"}, "plugin": {"id": "default"}},
        }

        def cloud_cli(argv, **kwargs):
            self.assertNotIn(token, str(argv))
            self.assertNotIn("HF_TOKEN", kwargs["env"])
            if argv[1] == "download" and argv[-1].endswith("public.pem"):
                generate_key(self.root / "private.pem", argv[-1])
            if argv[1] == "exec" and str(argv[argv.index("-f") + 1]).endswith("launch.py"):
                launcher = Path(argv[argv.index("-f") + 1]).read_text(encoding="utf-8")
                compile(launcher, "launch.py", "exec")
                self.assertNotIn(token, launcher)
                self.assertIn("token = unseal(", launcher)
                raise subprocess.CalledProcessError(1, argv)
            self.assertNotIn("input", kwargs)

        with (
            patch.dict(os.environ, {"HF_TOKEN": token}),
            patch("harness.cloud_runner._prepare_remote_run", return_value=context),
            patch("harness.decision_rules.prepare_remote_research"),
            patch("harness.colab_runner._stage_bundle", return_value=Path("staged.zip")),
            patch("harness.colab_runner.shutil.which", side_effect=lambda command: command),
            patch("harness.colab_runner._file_sha256", return_value="sha"),
            patch("harness.colab_runner.subprocess.run", side_effect=cloud_cli) as cli,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                run_via_colab("exp001.yaml")
        self.assertEqual([call.args[0][1] for call in cli.call_args_list],
                         ["new", "upload", "exec", "download", "exec", "stop"])

    def test_hf_oauth_token_roundtrips_and_consumes_the_private_key(self):
        private_path = self.root / "private.pem"
        public_path = self.root / "public.pem"
        generate_key(private_path, public_path)
        token = "oauth.fixture." + "x" * 1800
        encrypted = seal(public_path, token)
        self.assertEqual(unseal(private_path, *encrypted), token)
        self.assertFalse(private_path.exists())

    def test_hf_token_requires_opt_in_and_is_blocked_in_artifacts(self):
        task = {"runtime": {"colab": {"forward_hf_token": True}}}
        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            self.assertIsNone(_colab_hf_token(task, dry_run=True))
            with self.assertRaisesRegex(ValueError, "Set a valid HF_TOKEN"):
                _colab_hf_token(task, dry_run=False)
        with patch.dict(os.environ, {"HF_TOKEN": "hf_testSecretValue"}):
            self.assertIsNone(_colab_hf_token({}, dry_run=False))
        with patch.dict(os.environ, {"HF_TOKEN": "oauth.fixture-value_1"}):
            self.assertEqual(_colab_hf_token(task, dry_run=False), "oauth.fixture-value_1")
        with patch.dict(os.environ, {"HF_TOKEN": "oauth\nfixture"}):
            with self.assertRaisesRegex(ValueError, "Set a valid HF_TOKEN"):
                _colab_hf_token(task, dry_run=False)
        artifact = self.root / "run.log"
        artifact.write_bytes(b"x" * (1024 * 1024 - 3) + b"hf_testSecretValue")
        with self.assertRaisesRegex(RuntimeError, "result export aborted"):
            _verify_no_token(self.root, [artifact.name], "hf_testSecretValue")

    def test_initial_validation_only_for_verified_first_root(self):
        from harness.cloud_job_runner import CloudJob, CloudJobManager
        root, _ = make_workspace(root_path=self.root)
        manager = CloudJobManager(root)
        exp_dir = manager.artifacts_dir / "exp000"
        exp_dir.mkdir()
        job = CloudJob("job_initial", "colab", "configs/exp000.yaml", "exp000",
                       artifact_dir=str(exp_dir.relative_to(root)), log_file="test.log",
                       artifact_identity_verified=True, auto_sync=False)
        (exp_dir / "oof_predictions.csv").touch()

        def seal(**fields):
            experiment = {"id": job.exp_id, "branch": "baseline", "parent_id": None, **fields}
            content = yaml.safe_dump({"experiment": experiment}).encode()
            (exp_dir / "run_config.yaml").write_bytes(content)
            manifest = {"files": {"run_config.yaml": hashlib.sha256(content).hexdigest()}}
            (exp_dir / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        for fields in ({"parent_id": "previous"}, {"branch": "feat"}, {"id": "different"}):
            seal(**fields)
            self.assertFalse(manager._initial_validation(job, exp_dir))
        seal()
        with patch("harness.cloud_job_runner.subprocess.run",
                   return_value=subprocess.CompletedProcess([], 0, "", "")) as audit:
            manager._handle_post_run(job)
            self.assertIn("--allow-initial", audit.call_args.args[0])
            self.assertIn("validation", audit.call_args.args[0])
            self.assertNotIn("Meaningful effect", (root / "test.log").read_text(encoding="utf-8"))
            job.baseline_csv = "missing.csv"
            manager._handle_post_run(job)
            self.assertNotIn("--allow-initial", audit.call_args.args[0])
            self.assertIn("--baseline", audit.call_args.args[0])
        job.baseline_csv = None
        job.artifact_identity_verified = False
        self.assertFalse(manager._initial_validation(job, exp_dir))
        job.artifact_identity_verified = True
        (exp_dir / "run_config.yaml").write_bytes(b"changed")
        self.assertFalse(manager._initial_validation(job, exp_dir))
        seal()
        other = manager.artifacts_dir / "previous"
        other.mkdir()
        (other / "artifact_manifest.json").touch()
        self.assertFalse(manager._initial_validation(job, exp_dir))

    def test_generated_skill_covers_agent_dispatch_and_result_checks(self):
        from harness.skill_injector import generate_skill_content
        content = generate_skill_content({"execution": {"backend": "colab", "locked": True}})
        for command in ("cloud preflight --provider colab", "cloud consent --provider colab",
                        "run_smoke_test", "run_full_validation", "--gpu CPU", "default T4", "wait_cloud_job",
                        "inspect_cloud_job", "job.artifact_identity_verified", "job.log_file"):
            self.assertIn(command, content)

    def test_worker_failure_survives_agent_restart(self):
        from harness.cloud_job_runner import CloudJob, CloudJobManager
        root, _ = make_workspace(root_path=self.root)
        project = HarnessProject.discover(root)
        context = {
            "project": project, "exp_id": "exp001", "task_id": project.task_id, "config_sha256": "sha",
            "config_rel": "configs/exp001.yaml", "cfg": {},
            "fingerprint": {"fingerprint": "data"}, "model_resource_plan": SimpleNamespace(required_sources=[]),
            "runtime": {"core": {"version": "1"}, "plugin": {"id": "default"}},
        }
        for command, phase in (("new", "provisioning"), ("upload", "upload"),
                               ("exec", "execution"), ("download", "download")):
            job = CloudJob(f"job_{command}", "colab", context["config_rel"], "exp001",
                           task_id=project.manifest["task_id"], config_sha256="sha", status="RUNNING")
            CloudJobManager(root)._persist_job(job)
            calls = []

            def fail(argv, **kwargs):
                calls.append(argv)
                if argv[1] == command:
                    raise subprocess.CalledProcessError(7, argv, stderr="private provider output")

            with (
                self.subTest(command=command),
                patch("harness.cloud_runner._prepare_remote_run", return_value=context),
                patch("harness.colab_runner._stage_bundle", return_value=Path("staged.zip")),
                patch("harness.colab_runner.shutil.which", return_value="colab"),
                patch("harness.colab_runner._file_sha256", return_value="sha"),
                patch("harness.colab_runner.subprocess.run", side_effect=fail),
                patch("harness.decision_rules.prepare_remote_research"),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                run_via_colab("exp001.yaml", job_id=job.job_id, gpu="CPU")
            self.assertNotIn("--gpu", calls[0])
            self.assertEqual(calls[-1][1], "stop")
            restored = CloudJobManager(root).get_job(job.job_id)
            self.assertEqual(restored["status"], "FAILED")
            self.assertIn(f"Colab {phase} failed", restored["error_message"])
            self.assertIn("exit code 7", restored["error_message"])
            self.assertNotIn("private provider output", str(restored))
            self.assertFalse(restored["artifact_identity_verified"])

    def test_failed_transfer_releases_session_and_never_publishes(self):
        project = SimpleNamespace(root=self.root, artifacts_dir=self.root / "artifacts")
        context = {
            "project": project, "exp_id": "exp001", "task_id": "dummy", "config_sha256": "sha",
            "config_rel": "configs/exp001.yaml", "cfg": {},
            "fingerprint": {"fingerprint": "data"}, "model_resource_plan": SimpleNamespace(required_sources=[]),
            "runtime": {"core": {"version": "1"}, "plugin": {"id": "default"}},
        }
        calls = []

        def cloud_cli(argv, **kwargs):
            calls.append(argv)
            if argv[1] == "upload":
                raise subprocess.CalledProcessError(1, argv)

        with (
            patch("harness.cloud_runner._prepare_remote_run", return_value=context),
            patch("harness.colab_runner._stage_bundle", return_value=Path("staged.zip")),
            patch("harness.colab_runner.shutil.which", return_value="colab"),
            patch("harness.colab_runner._file_sha256", return_value="sha"),
            patch("harness.colab_runner.subprocess.run", side_effect=cloud_cli),
            patch("harness.decision_rules.prepare_remote_research"),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                run_via_colab("exp001.yaml")

        self.assertEqual([argv[1] for argv in calls], ["new", "upload", "stop"])
        self.assertEqual(len({argv[3] for argv in calls}), 1)
        self.assertEqual(calls[0][-2:], ["--gpu", "T4"])
        self.assertFalse(project.artifacts_dir.exists())
