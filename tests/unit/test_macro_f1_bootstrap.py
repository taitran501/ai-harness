"""Parity and fallback checks for fixed-vocabulary paired F1."""
import json
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from harness.decision_rules import (
    _cached_evaluation, _prepare_f1, evaluate_decision_rule, paired_metric_bootstrap, policy_directory,
    register_decision_rule, reserve_comparison_slot,
)
from harness.evaluation import evaluate
from harness.oof_revalidation import score_predictions
from harness.plugins import TaskPlugin
from harness.paired_f1 import PreparedF1
from harness.project import HarnessProject
from harness.task_spec import load_active_task_spec
from tests.fixtures import make_submission_evidence, rule_document, task, workspace_with_verified_pair


class MacroF1BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.spec = task("multiclass_classification", "macro_f1", "maximize")
        self.sub = self.spec.subtasks["target"]
        self.sub.classes = ["b", "a", "absent"]
        self.truth = pd.DataFrame({"id": range(6), "target": list("baabaa")})
        self.a = self.item(list("baabba"))
        self.b = self.item(list("aaaaaa"))

    def item(self, labels):
        frame = pd.DataFrame({"id": self.truth.id, "pred_target": labels})
        score = evaluate(self.spec, self.truth, {"ids": self.truth.id.tolist(), "pred_target": labels})
        return dict(plugin=TaskPlugin(), cfg={}, frame=frame, truth=self.truth, score=score["primary_score"])

    def test_repeated_rows_and_absent_classes_match_generic_evaluator(self):
        score = _prepare_f1(self.spec, self.a, self.b)
        for idx in (np.array([0, 0, 0]), np.array([4, 4, 3, 2]), np.arange(6)):
            sampled = self.truth.iloc[idx].reset_index(drop=True)
            sampled["id"] = range(len(idx))
            for item in (self.a, self.b):
                frame = item["frame"]
                result = evaluate(self.spec, sampled, {"ids": sampled.id.tolist(),
                                  "pred_target": frame.pred_target.iloc[idx].tolist()})
                self.assertEqual(score(self.truth, frame, idx), result["primary_score"])

    def test_row_stratified_and_unequal_group_intervals_match_direct_counts(self):
        def direct(truth, frame, idx):
            pairs = list(zip(truth.target.to_numpy()[idx], frame.pred_target.to_numpy()[idx]))
            values = []
            for label in self.sub.classes:
                hits = pairs.count((label, label))
                support = sum(pair.count(label) for pair in pairs)
                values.append(2 * hits / support if support else 0)
            return float(np.mean(values))

        prepared = _prepare_f1(self.spec, self.a, self.b)
        for sampling in ({}, {"groups": [1, 1, 1, 2, 2, 3]}, {"strata": self.truth.target}):
            def interval(scorer):
                return paired_metric_bootstrap(self.truth, self.a["frame"], self.b["frame"],
                                               scorer, seed=57, resamples=1000, **sampling)
            self.assertEqual(interval(prepared), interval(direct))

    def test_custom_scorer_mask_or_unverified_score_keeps_generic_path(self):
        class Custom(TaskPlugin):
            def evaluate_predictions(self, *args):
                raise AssertionError("Must not invoke the custom plugin during preparation")

        for change in ({"plugin": Custom()}, {"cfg": {"paths": {"metrics_evaluator": "custom"}}},
                       {"score": 0.99}):
            self.assertIsNone(_prepare_f1(self.spec, self.a, {**self.b, **change}))
        with patch.object(self.spec, "compute_evaluation_masks", return_value={"target": [True, False]}):
            self.assertIsNone(_prepare_f1(self.spec, self.a, self.b))
        for classes in ([], ["a", "b", "b"], ["other", "labels"]):
            self.sub.classes = classes
            self.assertIsNone(_prepare_f1(self.spec, self.a, self.b))

    def test_every_batched_draw_matches_scalar_f1_with_nonuniform_groups_and_strata(self):
        rng = np.random.default_rng(14)
        y, a, b = rng.integers(0, 4, size=(3, 43))
        groups = [np.flatnonzero(np.arange(43) % 8 == i) for i in range(8)]
        for metric in ("macro_f1", "micro_f1", "weighted_f1"):
            scorer = PreparedF1(y, {id(a): a, id(b): b}, 5, metric, 0.7)
            for units, strata in ((None, None), (groups, None), (None, groups)):
                with self.subTest(metric=metric, grouped=bool(units), stratified=bool(strata)):
                    actual = scorer.paired_differences(a, b, np.random.default_rng(16), 269, units, strata)
                    expected = []
                    reference = np.random.default_rng(16)
                    for _ in range(269):
                        if units:
                            idx = np.concatenate([units[i] for i in reference.integers(0, len(units), len(units))])
                        elif strata:
                            idx = np.concatenate([reference.choice(s, len(s), replace=True) for s in strata])
                        else:
                            idx = reference.integers(0, len(y), len(y))
                        expected.append(scorer(y, a, idx) - scorer(y, b, idx))
                    np.testing.assert_array_equal(actual, expected)

    def test_weighted_and_micro_f1_match_generic_including_missing_class(self):
        for metric in ("weighted_f1", "micro_f1"):
            self.spec = task("multiclass_classification", metric, "maximize")
            self.spec.subtasks["target"].classes = ["absent", "a", "b"]
            candidate = self.item(list("baabba"))
            control = self.item(list("aaaaaa"))
            scorer = _prepare_f1(self.spec, candidate, control)
            self.assertIsNotNone(scorer)
            idx = np.array([0, 2, 2, 4, 4])
            sampled = self.truth.iloc[idx].reset_index(drop=True)
            sampled["id"] = range(len(idx))
            for item in (candidate, control):
                frame = item["frame"]
                expected = evaluate(self.spec, sampled, {"ids": sampled.id.tolist(),
                                    "pred_target": frame.pred_target.iloc[idx].tolist()})
                self.assertEqual(scorer(self.truth, frame, idx), expected["primary_score"])

    def test_memory_cap_falls_back_without_changing_rng_or_interval(self):
        scorer = _prepare_f1(self.spec, self.a, self.b)
        def measured():
            return paired_metric_bootstrap(self.truth, self.a["frame"], self.b["frame"], scorer,
                                           seed=87, groups=[2, 1, 1, 3, 3, 3], resamples=1001, direction="minimize")
        expected = measured()
        with patch("harness.paired_f1.MAX_SUMMARY_CELLS", 1):
            self.assertEqual(measured(), expected)

    def test_registered_decision_uses_prepared_numeric_label_scorer(self):
        root, path = workspace_with_verified_pair(primary_metric="macro_f1")
        self.addCleanup(shutil.rmtree, root)
        spec, project = load_active_task_spec(path), HarnessProject.discover(root)
        rule = rule_document()
        rule["metric"]["name"] = "macro_f1"
        registration = register_decision_rule(rule, project=project, task_spec=spec)
        cfg = dict(experiment=dict(id="candidate"), validation=dict(partition="oof"),
                   research=dict(decision_rule_id=registration["rule_id"]))
        reserve_comparison_slot(project, spec, cfg)
        make_submission_evidence(root, "candidate", labels=[0.0, 1.0] * 20, cfg=cfg)
        candidate = dict(kind="full_run", id="candidate", partition="oof")
        with patch("harness.oof_revalidation.score_predictions", wraps=score_predictions) as generic:
            result = evaluate_decision_rule(rule, candidate, project=project, task_spec=spec,
                                            registration=registration)
        self.assertEqual(result["outcome"], "supported")
        self.assertAlmostEqual(result["uncertainty"]["lower_bound"], 2 / 3)
        self.assertLess(generic.call_count, 10)
        with patch("harness.decision_rules.paired_metric_bootstrap", side_effect=AssertionError("cache miss")):
            again = evaluate_decision_rule(rule, candidate, project=project, task_spec=spec, registration=registration)
        self.assertEqual(result, again)
        self.assertIsNone(_cached_evaluation(project, {**result, "rule_id": "rule-different"}))
        self.assertIsNone(_cached_evaluation(project, {**result, "comparison_slot": None}))
        index_path = policy_directory(project) / "evaluations.json"
        index_path.write_text(json.dumps({"evaluations": {"other": result["evaluation_id"]}}))
        self.assertIsNone(_cached_evaluation(project, result))
