import json
import shutil
import unittest

import numpy as np

from harness.decision_rules import paired_metric_bootstrap
from harness.project import HarnessProject
from harness.regression_checks import check_regressions
from harness.task_spec import load_active_task_spec
from tests.fixtures import make_submission_evidence, workspace_with_verified_pair
from tests.fixtures import make_workspace, task_document
from tests.integration.test_episode_comparison import action


def group(name, where, **overrides):
    return {"name": name, "where": where, "min_units": 5, "max_drop": .1, **overrides}


class RegressionTests(unittest.TestCase):
    def pair(self, metric="accuracy"):
        root, config = workspace_with_verified_pair(primary_metric=metric)
        self.addCleanup(shutil.rmtree, root)
        self.project = HarnessProject.discover(root)
        self.spec = load_active_task_spec(config)
        # The overall score rises, but one subset loses all ten correct responses.
        make_submission_evidence(root, "candidate", labels=[0, 1, 1, 1] * 10)
        return root

    def check(self, groups, **opts):
        return check_regressions(self.project, self.spec, "control", "candidate",
                                 groups, resamples=1000, **opts)

    def test_cli_group_drop_hidden_by_overall_gain(self):
        root = self.pair()
        rules = [
            group("overall", {}),
            group("subset", {"id": list(range(2, 40, 4))}),
            group("small", {"id": 2}),
            group("empty", {"id": 41}),
            group("overlap", {"label": 0, "id": [0, 2, 4, 6, 8, 10]}, max_drop=.5),
        ]
        (root / "groups.json").write_text(json.dumps({"groups": rules, "resamples": 1000}))
        report = action(root, "check_regressions", "--param-file", "groups.json")
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual(report["overall_gain"], .25)
        overall, subset, small, empty, overlap = report["groups"]
        self.assertEqual(subset["status"], "regression")
        self.assertEqual(subset["units"], 10)
        self.assertEqual(subset["interval"]["upper_bound"], -1)
        self.assertAlmostEqual(overall["interval"]["alpha"], .005)
        self.assertEqual(overlap["status"], "inconclusive")
        self.assertFalse(overlap["observed_drop_exceeds_limit"])
        self.assertTrue(small["observed_drop_exceeds_limit"])
        self.assertEqual(small["status"], "insufficient_units")
        self.assertIsNone(small["interval"])
        self.assertIsNone(empty["observed_drop_exceeds_limit"])
        self.assertEqual(empty["rows"], 0)
        self.assertEqual(self.check(rules), report)

    def test_independent_units_and_minimum(self):
        self.pair()
        rule = group("overall", {})
        result = self.check([rule], unit_column="label")["groups"][0]
        self.assertEqual((result["rows"], result["units"]), (40, 2))
        self.assertEqual(result["status"], "insufficient_units")
        result = self.check([dict(rule, min_units=2)], unit_column="label")["groups"][0]
        self.assertEqual(result["interval"]["unit"], "group")
        self.assertEqual(result["status"], "inconclusive")

    def test_macro_f1_recomputed_on_slice(self):
        self.pair("macro_f1")
        result = self.check([group("mixed", {"id": list(range(8))})])["groups"][0]
        self.assertAlmostEqual(result["baseline_score"], 1 / 3)
        self.assertAlmostEqual(result["candidate_score"], (.8 + 2 / 3) / 2)
        self.assertEqual(result["interval"]["invalid_resamples"], 0)

    def test_regression_metrics_use_actual_loss_and_cluster_units(self):
        for metric in ("mae", "rmse"):
            with self.subTest(metric=metric):
                doc = task_document(primary_metric=metric, direction="minimize", task_type="regression")
                doc["task"]["data_config"]["group_column"] = "subject"
                doc["task"]["subtasks"] = [{"id": "label", "column": "label",
                                            "task_type": "regression", "primary_metric": metric,
                                            "direction": "minimize"}]
                root, config = make_workspace(task=doc, train_csv="id,subject,label\n" +
                    "".join(f"{i},{i // 2},{i}\n" for i in range(40)))
                self.addCleanup(shutil.rmtree, root)
                self.project = HarnessProject.discover(root)
                self.spec = load_active_task_spec(config)
                make_submission_evidence(root, "control")
                make_submission_evidence(root, "candidate", labels=[i + (i % 2) * 2 for i in range(40)])
                row = self.check([group("all", {})])["groups"][0]
                self.assertEqual(row["units"], 20)
                self.assertEqual(row["status"], "regression")
                self.assertAlmostEqual(row["gain"], -1 if metric == "mae" else -(2 ** .5))

    def test_invalid_rules_and_unit_column_rejected(self):
        self.pair()
        valid = group("a", {})
        for rules in ([], [valid, valid], [group("a", {"unknown": "x"})],
                      [group("a", {"id": []})], [group("a", {}, max_drop=-.1)],
                      [group("a", {}, max_drop=float("nan"))], [group("a", {}, min_units=True)],
                      [dict(valid, unrecognized=True)]):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                self.check(rules)
        with self.assertRaises(ValueError):
            self.check([valid], unit_column="absent")

    def test_minimize_direction_and_legacy_lower_bound(self):
        a = np.arange(10)
        def mean(t, frame, indices):
            return frame[indices].mean()
        old = paired_metric_bootstrap(a, a + 1, a, mean, direction="minimize", resamples=1000)
        self.assertIsNone(old["upper_bound"])
        self.assertAlmostEqual(old["alpha"], .05)
        both = paired_metric_bootstrap(a, a + 1, a, mean, direction="minimize",
                                       resamples=1000, two_sided=True)
        self.assertAlmostEqual(both["alpha"], .025)
        self.assertAlmostEqual(both["upper_bound"], -1)
