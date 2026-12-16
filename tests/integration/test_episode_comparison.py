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
from tests.fixtures import make_workspace, make_submission_evidence, workspace_with_verified_pair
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


SCRIPT = """
import os, csv, json
from pathlib import Path
from harness.script_validation import load_validation_manifest
from harness.episode_trace import write_episode_trace

ids = [i for p in load_validation_manifest()['partitions'] for i in p['validation_ids']]
candidate = os.environ['HARNESS_EXP_ID'] == 'candidate'
traces = []
with (Path(os.environ['HARNESS_EXP_DIR']) / 'oof_predictions.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['id', 'pred_calls'])
    for i in reversed(ids):
        calls = [{'name':'lookup', 'args':{'secret':'private value'}}] * (int(i) % 3 if candidate else 0)
        writer.writerow([i, json.dumps(calls)])
        traces.append((i, [('input', 'sensitive input'), ('output', calls), ('stop', len(calls))]))
write_episode_trace(traces)
with (Path(os.environ['HARNESS_EXP_DIR']) / 'test_predictions.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['id', 'pred_calls'])
    writer.writerow([42, json.dumps([{'name':'x'}] if candidate else [])])
    writer.writerow([41, '[]'])
"""

SCORER = """
def evaluate(truth, predictions):
    scores = {str(i): float(len(calls) == int(label)) for i, label, calls in
              zip(truth.id, truth.label, predictions['pred_calls'])}
    return {'primary_score': sum(scores.values()) / len(scores), 'episode_scores': scores}
"""


class InteractiveScriptTests(unittest.TestCase):
    def test_script_smoke_and_full_pair(self):
        from harness.runner import UniversalRunner

        with tempfile.TemporaryDirectory() as tmp:
            task = {"task": {
                "name": "Script agent", "id": "agent", "task_type": "interactive_agent",
                "primary_metric": "episode_score", "direction": "maximize",
                "data": {"id_column": "id", "train_path": "dataset/train.csv", "fold_column": "fold",
                         "test_path": "dataset/test.csv"},
                "validation": {"strategy": "kfold", "num_folds": 2},
                "subtasks": {"calls": {"column": "label", "task_type": "interactive_agent"}},
                "paths": {"metrics_evaluator": "episode_metric:evaluate"},
            }}
            root, config = make_workspace(root_path=Path(tmp), task=task,
                train_csv="id,label,fold\n" + "".join(f"{i},{i%3},{i%2}\n" for i in range(12)))
            (root / "predict.py").write_text(SCRIPT, encoding="utf-8")
            (root / "dataset/test.csv").write_text("id\n41\n42\n", encoding="utf-8")
            (root / "episode_metric.py").write_text(SCORER, encoding="utf-8")
            source = str(Path(__file__).resolve().parents[2])
            for name in ("smoke", "control", "candidate"):
                probe = name == "smoke"
                args = SimpleNamespace(project_root=str(root), task_config=None,
                                       fold=0 if probe else None, debug=probe, probe_samples=None)
                cfg = {"experiment": {"id": name, "branch": "baseline", "parent_id": None,
                                      "problem_addressed": "Check episode alignment",
                                      "hypothesis": "The scripted baseline predicts empty actions",
                                      "intervention": "Change the script action count"},
                       "execution": {"mode": "script", "entrypoint": "predict.py"},
                       "paths": task["task"]["paths"]}
                with patch.dict(os.environ, {"PYTHONPATH": source}):
                    runner = UniversalRunner(cfg, f"{name}.yaml", args)
                    runner.run()
                self.assertEqual(runner.run_kind, "probe" if probe else "full")
            report = action(root, "compare_experiments")
            from harness.candidate_preflight import run_candidate_preflight
            pair = runner.final_exp_dir.parent
            preflight = run_candidate_preflight(root, pair / "candidate/test_predictions.csv",
                                                pair / "control/test_predictions.csv")
            self.assertEqual(preflight["similarity"]["changed_rows"], 1)
            self.assertEqual(preflight["verdict"], "REQUIRES_PAIRED_GAIN")
            self.assertEqual(report["outcomes"], {"improved": 8, "regressed": 0, "tied": 4})
            self.assertEqual(report["first_difference_by_stage"], {"output": 8})
            self.assertEqual(report["trace_coverage"], {"matched": 4, "changed": 8})
            detail = action(root, "inspect_episode", "--episode-id", "1")
            self.assertEqual(detail["episode"]["trace"]["step"], 1)
            self.assertNotIn("private value", json.dumps(detail))
            traces = (runner.final_exp_dir / "episode_trace.jsonl").read_text()
            self.assertNotIn("sensitive input", traces)
            self.assertNotIn("private value", traces)
