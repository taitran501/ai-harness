"""Counterexamples for metric, holdout, and resampling contracts."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from harness.decision_rules import _confirmation_split, EvidenceNotComparable, paired_metric_bootstrap
from harness.candidate_preflight import run_candidate_preflight, validate_candidate_pitch
from harness.artifacts import validate_run
from harness.evaluation import evaluate, PredictionContractError
from harness.project import HarnessProject
from harness.run_data import resolve_execution_scope
from harness.task_spec import UniversalTaskSpec
from tests.fixtures import make_workspace, task_document
from tests.evidence_fixtures import seal_fixture


def task(kind, metric, *, classes=None, direction="maximize", **validation):
    target = dict(id="label", column="label", task_type=kind, primary_metric=metric,
                  classes=classes or [], direction=direction)
    return dict(name="checks", task_type=kind, id_column="id", primary_metric=metric,
                direction=direction, subtasks=[target], validation=validation)


class ScientificIntegrityTests(unittest.TestCase):
    def test_legacy_scorer_compatibility_is_metric_specific(self):
        old_hash = "73cd5ef7c201d56805807ca1964047216938284df38292c7ef018c55b5672ed6"
        with tempfile.TemporaryDirectory() as tmp:
            for metric, direction in (("accuracy", "maximize"), ("brier_score", "minimize")):
                spec = UniversalTaskSpec.from_dict(task("multiclass_classification", metric,
                                                        classes=[0, 1, 2], direction=direction))
                run = Path(tmp) / metric
                seal_fixture(run, spec, scorer_sha256=old_hash)
                if metric == "accuracy":
                    self.assertEqual(validate_run(run, spec)["scorer_sha256"], old_hash)
                else:
                    with self.assertRaisesRegex(ValueError, "scorer_sha256"):
                        validate_run(run, spec)

    def test_runs_sealed_by_previous_strict_scorer_stay_valid(self):
        previous_strict = "7996f6994be14a7ec3ceb0ff5cc4c6064401b069e6795cba17bf7580b4025937"
        with tempfile.TemporaryDirectory() as tmp:
            spec = UniversalTaskSpec.from_dict(task("multiclass_classification", "brier_score",
                                                    classes=[0, 1, 2], direction="minimize"))
            run = Path(tmp) / "brier"
            seal_fixture(run, spec, scorer_sha256=previous_strict)
            self.assertEqual(validate_run(run, spec)["scorer_sha256"], previous_strict)

    def test_absent_class_keeps_its_probability_column(self):
        truth = pd.DataFrame({"id": range(4), "label": [0, 1, 0, 1]})
        order = [2, 0, 1]
        for metric, direction in (("brier_score", "minimize"), ("pr_auc", "maximize")):
            spec = UniversalTaskSpec.from_dict(task("multiclass_classification", metric,
                                                    classes=order, direction=direction))
            def score(p):
                labels = np.asarray(order)[np.argmax(p, axis=1)]
                return evaluate(spec, truth, dict(label=labels, proba_label=p, classes_label=order))["primary_score"]

            perfect = score([[0, 1, 0], [0, 0, 1]] * 2)
            wrong = score([[1, 0, 0]] * 4)
            if metric == "brier_score":
                self.assertEqual((perfect, wrong), (0, 2))
            else:
                self.assertAlmostEqual(perfect, 2 / 3)
                self.assertGreater(perfect, wrong)

    def test_generation_rejects_missing_and_only_runs_requested_scorer(self):
        spec = UniversalTaskSpec.from_dict(task("text_generation", "exact_match"))
        truth = pd.DataFrame({"id": [1], "label": ["nan"]})
        for value in (None, np.nan, pd.NA, ["nan"]):
            with self.assertRaises(PredictionContractError):
                evaluate(spec, truth, {"label": [value]})
        with patch("harness.evaluation.compute_edit_distance", side_effect=AssertionError):
            self.assertEqual(evaluate(spec, truth, {"label": ["nan"]})["primary_score"], 1)

    def test_degenerate_resampling_is_not_support(self):
        values = np.arange(6)
        for options in ({"groups": ["one"] * 6}, {"strata": values}):
            with self.assertRaisesRegex(EvidenceNotComparable, "INSUFFICIENT_INDEPENDENT_UNITS"):
                paired_metric_bootstrap(values, values, values, None, **options)
        result = paired_metric_bootstrap(values, values, values, lambda t, p, i: p[i].mean(),
                                         groups=[1, 1, 2, 2, 3, 3], resamples=1000)
        self.assertEqual(result["units"], 3)
        self.assertEqual(result["lower_bound"], 0)

    def test_confirmation_requires_an_executed_disjoint_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "validation_partitions.json"
            part = dict(fold=0, train_ids=[0, 1], validation_ids=[2, 3])
            def check(strategy, actual, **cfg):
                spec = UniversalTaskSpec.from_dict(task("binary_classification", "accuracy",
                    classes=[0, 1], strategy=strategy, partition="confirmation"))
                path.write_text(json.dumps(dict(required_partitions=[part], partitions=[actual])))
                return _confirmation_split(directory, spec, {"validation": cfg})

            self.assertTrue(check("holdout", part))
            with self.assertRaises(EvidenceNotComparable):
                check("kfold", part)
            with self.assertRaises(EvidenceNotComparable):
                check("holdout", part, dev_split_name="train")
            for ids in ([], [1, 2], [4, 5]):
                with self.assertRaises(EvidenceNotComparable):
                    check("holdout", dict(part, train_ids=ids))

    def workspace(self, doc, frame):
        root, _ = make_workspace(task=doc, train_csv=frame.to_csv(index=False))
        self.addCleanup(shutil.rmtree, root)
        return HarnessProject.discover(root)

    def test_declared_files_take_precedence_over_embedded_folds(self):
        frame = pd.DataFrame(dict(id=range(4), label=[1, 0, 1, 0], fold=[0, 0, 1, 1]))
        project = self.workspace(task_document(), frame)
        for key in ("train_path", "split_path"):
            with self.assertRaises(FileNotFoundError):
                resolve_execution_scope(project, {"paths": {key: "missing.csv"}})
        cfg = {"paths": {"split_path": "folds.csv"}}
        frame.iloc[::-1].to_csv(project.root / "folds.csv", index=False)
        self.assertTrue(resolve_execution_scope(project, cfg)["complete_selection"])
        frame.assign(fold=1-frame.fold).to_csv(project.root / "folds.csv", index=False)
        with self.assertRaisesRegex(ValueError, "disagree"):
            resolve_execution_scope(project, cfg)

    def test_holdout_requires_validation_groups(self):
        doc = task_document()
        doc["task"]["validation"] = {"strategy": "holdout"}
        doc["task"]["data_config"].update(group_column="speaker", dev_path="dataset/dev.csv")
        frame = pd.DataFrame(dict(id=range(4), speaker=range(4), label=[1, 0, 1, 0]))
        project = self.workspace(doc, frame)
        dev = frame.assign(id=frame.id+4, speaker=frame.speaker+4)
        for invalid in (dev.drop(columns="speaker"), dev.assign(speaker=None)):
            invalid.to_csv(project.root / "dataset/dev.csv", index=False)
            with self.assertRaisesRegex(ValueError, "group column"):
                resolve_execution_scope(project, {})
        dev.to_csv(project.root / "dataset/dev.csv", index=False)
        self.assertTrue(resolve_execution_scope(project, {})["complete_selection"])

    def test_unique_transcripts_use_unstratified_folds(self):
        frame = pd.DataFrame(dict(id=range(8), label=[f"phrase {i}" for i in range(8)]))
        for kind in ("speech_recognition", "text_generation"):
            doc = task(kind, "wer", direction="minimize", strategy="kfold", num_folds=2)
            project = self.workspace({"task": doc}, frame)
            self.assertTrue(resolve_execution_scope(project, {})["complete_selection"])
            candidate, incumbent = project.root / "a.csv", project.root / "b.csv"
            frame.iloc[::-1].to_csv(candidate, index=False)
            frame.to_csv(incumbent, index=False)
            result = run_candidate_preflight(project.root, candidate, incumbent)
            self.assertEqual(result["similarity"]["disagreement"], 0)
            self.assertNotIn("spearman_rho", result["similarity"])
            self.assertFalse(validate_candidate_pitch(project.root, result["preflight_id"])["allowed"])
            frame.assign(label="new transcription").to_csv(candidate, index=False)
            result = run_candidate_preflight(project.root, candidate, incumbent)
            self.assertEqual(result["similarity"]["disagreement"], 1)
            self.assertTrue(validate_candidate_pitch(project.root, result["preflight_id"])["allowed"])
