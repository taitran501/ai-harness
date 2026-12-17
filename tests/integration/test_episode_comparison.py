import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness.episode_comparison import compare_experiments
from harness.episode_trace import first_difference, write_episode_trace
from harness.project import HarnessProject
from harness.task_spec import load_active_task_spec
from tests.fixtures import make_submission_evidence, workspace_with_verified_pair
from tools.agent_bridge_cli import main


def action(root, name, *args):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout), patch.dict(os.environ), patch.object(sys, "path", sys.path.copy()):
        code = main(["--project-root", str(root), "act", "--action", name,
                     "--baseline", "control", "--candidate", "candidate", *args])
    if code:
        raise AssertionError(stdout.getvalue()[-900:])
    return json.loads(stdout.getvalue())["observation"]["data"]


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root, config = workspace_with_verified_pair()
        self.addCleanup(shutil.rmtree, self.root)
        self.spec = load_active_task_spec(config)
        self.project = HarnessProject.discover(self.root)
        self.directory = make_submission_evidence(self.root, "candidate", labels=[0, 1, 1, 0] * 10)

    def compare(self, **options):
        return compare_experiments(self.project, self.spec, "control", "candidate", **options)

    def test_bridge_reports_canceling_changes_and_no_unobserved_trace(self):
        result = action(self.root, "compare_experiments", "--limit", "2")
        self.assertEqual(result["matched"], 40)
        self.assertEqual(result["next_offset"], 2)
        self.assertEqual(result["gain"], 0)
        self.assertEqual(result["outcomes"], {"improved": 10, "regressed": 10, "tied": 20})
        self.assertEqual(result["trace_coverage"], {"unavailable": 40})
        self.assertEqual(result["changed_predictions"], 20)
        detail = action(self.root, "inspect_episode", "--episode-id", "2")
        self.assertEqual(detail["episode"]["outcome"], "regressed")
        self.assertEqual(detail["episode"]["changed_outputs"], ["pred_label"])
        self.assertNotIn("episodes", detail)

    def test_non_additive_metric_has_no_invented_wins(self):
        root, config = workspace_with_verified_pair(primary_metric="macro_f1")
        self.addCleanup(shutil.rmtree, root)
        make_submission_evidence(root, "candidate")
        result = compare_experiments(HarnessProject.discover(root), load_active_task_spec(config),
                                     "control", "candidate")
        self.assertIsNone(result["outcomes"])
        self.assertNotIn("gain", result["episodes"][0])

    def test_tampering_unsealed_trace_and_identity_drift_rejected(self):
        trace = self.directory / "episode_trace.jsonl"
        trace.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unsealed"):
            self.compare()
        trace.unlink()
        manifest = self.directory / "artifact_manifest.json"
        data = json.loads(manifest.read_text())
        data["split_sha256"] = "e" * 64
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "split_sha256"):
            self.compare()
        (self.directory / "oof_predictions.csv").write_text("modified")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.compare()

    def test_bad_id_and_offset(self):
        for kwargs in ({"episode_id": "00"}, {"limit": 101}, {"offset": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.compare(**kwargs)
        with self.assertRaises(ValueError):
            compare_experiments(self.project, self.spec, "..", "candidate")

    def test_trace_writer_rejects_completed_run_and_detects_shorter_trace(self):
        with patch.dict(os.environ, {"HARNESS_EXP_DIR": str(self.directory)}):
            with self.assertRaisesRegex(ValueError, "active run"):
                write_episode_trace([])
        self.assertEqual(first_difference([["input", "a"]], [])["candidate_stage"], None)


class InteractiveScriptTests(unittest.TestCase):
    def test_script_smoke_and_full_pair(self):
        from harness.runner import UniversalRunner

        with tempfile.TemporaryDirectory() as tmp:
            import yaml
            from harness.onboarding import attach_local

            source = Path(__file__).resolve().parents[2]
            root = Path(tmp)
            shutil.copytree(source / "examples/interactive_agent", root, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".ai-harness", ".agents", "__pycache__"))
            attach_local(root, "configs/task.yaml", None)
            for name, probe in (("control", True), ("control", False), ("candidate", False)):
                args = SimpleNamespace(project_root=str(root), task_config=None,
                                       fold=0 if probe else None, debug=probe, probe_samples=None)
                config = root / f"configs/{name}.yaml"
                cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
                with patch.dict(os.environ, {"PYTHONPATH": str(source)}):
                    runner = UniversalRunner(cfg, str(config), args)
                    runner.run()
                self.assertEqual(runner.run_kind, "probe" if probe else "full")
            report = action(root, "compare_experiments")
            from harness.candidate_preflight import run_candidate_preflight
            pair = runner.final_exp_dir.parent
            preflight = run_candidate_preflight(root, pair / "candidate/test_predictions.csv",
                                                pair / "control/test_predictions.csv")
            self.assertEqual(preflight["similarity"]["changed_rows"], 1)
            self.assertEqual(preflight["verdict"], "REQUIRES_PAIRED_GAIN")
            self.assertEqual(report["outcomes"], {"improved": 6, "regressed": 3, "tied": 3})
            self.assertEqual(report["first_difference_by_stage"], {"output": 9})
            self.assertEqual(report["trace_coverage"], {"matched": 3, "changed": 9})
            result = action(root, "check_regressions", "--param-file", "groups.json")
            self.assertEqual(result["overall_gain"], .25)
            groups = result["groups"]
            self.assertEqual(groups[0]["status"], "regression")
            self.assertEqual(groups[1]["status"], "within_limit")
            self.assertEqual(groups[2]["status"], "insufficient_units")
            detail = action(root, "inspect_episode", "--episode-id", "1")
            self.assertEqual(detail["episode"]["trace"]["step"], 1)
            self.assertNotIn("demo-key", json.dumps(detail))
            traces = (runner.final_exp_dir / "episode_trace.jsonl").read_text()
            self.assertNotIn("demo-input", traces)
            self.assertNotIn("demo-key", traces)
