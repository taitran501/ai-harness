"""Boundary checks for the offline, agent-driven research example."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import live_research_trial as trial


class LiveResearchTrialTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"

    def test_disjoint_repeatable_split_and_isolated_attachment(self):
        train, holdout = trial.split_dataset()
        self.assertEqual((len(train), len(holdout)), (1437, 360))
        self.assertFalse(set(train.id).intersection(holdout.id))
        self.assertEqual(sorted(train.fold.value_counts()), [479] * 3)
        with patch("harness.skill_injector.install_global_skills") as install:
            memory = trial.initialize(self.root)
            self.assertEqual(memory.spec.name, "Digits discovery")
            self.assertFalse((self.root / "dataset/dev.csv").exists())
            self.assertTrue(train.equals(memory.spec.load_dataset_split("train", self.root)))
            self.assertTrue((self.root / ".agents/skills/harness/SKILL.md").exists())
            with self.assertRaises(FileExistsError):
                trial.initialize(self.root)
            install.assert_not_called()

    def test_dataset_identity_survives_restart_and_confirmation(self):
        for key, rows, features in (("iris", 150, 4), ("wine", 178, 13)):
            with self.subTest(key=key):
                root = self.root / key
                trial.initialize(root, dataset=key)
                memory = trial.discovery(root)
                self.assertEqual(trial.dataset_key(memory), key)
                self.assertEqual(trial.rule("oof", key)["multiplicity"]["family_id"], key)
                self.assertFalse((root / "dataset/dev.csv").exists())
                train = memory.spec.load_dataset_split("train", root)
                self.assertEqual(train.shape[1], features + 3)
                self.assertEqual(train.label.nunique(), 3)
                self.assertEqual(train.fold.nunique(), 3)
                holdout = trial.initialize(root / "confirmation", confirmation=True, dataset=key)
                self.assertEqual(trial.dataset_key(holdout), key)
                self.assertTrue(train.equals(holdout.spec.load_dataset_split("train", holdout.root)))
                dev = holdout.spec.load_dataset_split("dev", holdout.root)
                self.assertEqual(len(train) + len(dev), rows)
                self.assertFalse(set(train.id).intersection(dev.id))
                with self.assertRaisesRegex(ValueError, "discovery trial"):
                    trial.discovery(holdout.root)

    def test_probe_failure_prevents_full_run(self):
        memory = trial.initialize(self.root)
        with patch.object(trial, "run", return_value=1) as run:
            with self.assertRaisesRegex(RuntimeError, "Run failed"):
                trial.baseline(memory)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][-3:], ["--debug", "--fold", "0"])
        self.assertEqual(memory.sync(), [])
        original = self.root / "configs/exp000.yaml"
        saved = original.read_bytes()
        with patch.object(trial, "run", side_effect=ValueError("bad input")):
            with self.assertRaisesRegex(ValueError, "bad input"):
                trial.retry_baseline(self.root)
        self.assertEqual(original.read_bytes(), saved)
        self.assertEqual((self.root / "configs/exp000-retry1.yaml").read_bytes(), saved)
        reopened = trial.discovery(self.root)
        self.assertEqual(trial.attempt_path(reopened, "exp000").name, "exp000-retry2.yaml")
        self.assertEqual(trial.attempt_path(reopened, "exp001").name, "exp001.yaml")
        self.assertFalse(any(e["kind"] == "decision" for e in reopened.entries()))
        with patch.object(trial, "run", side_effect=[0, RuntimeError("entered full run")]) as run:
            with self.assertRaisesRegex(RuntimeError, "entered full run"):
                trial.retry_baseline(self.root)
            smoke, full = [call.args[0] for call in run.call_args_list]
            self.assertEqual(smoke, full + ["--debug", "--fold", "0"])
            self.assertIn(str(self.root / "configs/exp000-retry2.yaml"), full)
        with self.assertRaises(FileExistsError):
            trial.retry_baseline(self.root)

    def test_full_failure_cannot_reopen_smoke_retry(self):
        memory = trial.initialize(self.root)
        with self.assertRaisesRegex(ValueError, "failed discovery baseline"):
            trial.retry_baseline(self.root)
        with patch.object(trial, "run", side_effect=[0, 1]):
            with self.assertRaisesRegex(RuntimeError, "Run failed"):
                trial.baseline(memory)
        with self.assertRaisesRegex(ValueError, "failed discovery baseline"):
            trial.retry_baseline(self.root)
        with self.assertRaises(FileExistsError):
            trial.baseline(memory)

    def test_proposals_are_single_changes_and_disallow_custom_factories(self):
        examples = Path(trial.__file__).resolve().parents[1] / "examples/live_research_trial"
        proposals = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(examples.glob("round*.json"))]
        self.assertEqual(len(proposals), trial.HORIZON)
        for proposal in proposals:
            changes = trial.changed_settings({"model": trial.BASE_MODEL}, {"model": proposal["model"]})
            self.assertEqual([".".join(path) for path in changes], [proposal["path"]])
        bad = proposals[0]
        bad["model"]["params"]["C"] = 0.25
        with self.assertRaisesRegex(ValueError, "single model change"):
            trial.compare(None, "exp001", bad)
        bad["model"]["factory"] = "example.factory"
        with self.assertRaisesRegex(ValueError, "built-in"):
            trial.compare(None, "exp001", bad)

    def test_selection_requires_complete_history_and_both_checks(self):
        receipts = [
            {"candidate": trial.reference(f"exp{i:03d}", "oof"), "gain": gain,
             "control": trial.reference(trial.CONTROL, "oof"),
             "checks": {"metric_gain": "pass", "uncertainty": "pass"},
             "reason_codes": ["CONFIRMATION_REQUIRED"]}
            for i, gain in enumerate([0.01, 0.02, 0.02], 1)
        ]
        self.assertEqual(trial.select(receipts[::-1]), receipts[1])
        receipts[1]["checks"]["uncertainty"] = "fail"
        receipts[2]["checks"]["metric_gain"] = "fail"
        self.assertEqual(trial.select(receipts), receipts[0])
        receipts[0]["reason_codes"].append("EVIDENCE_MISSING")
        self.assertIsNone(trial.select(receipts))
        for invalid in (receipts[:2], [receipts[0]] * 3):
            with self.assertRaisesRegex(ValueError, "three comparisons"):
                trial.select(invalid)
        receipts[0]["candidate"]["partition"] = "confirmation"
        with self.assertRaisesRegex(ValueError, "discovery comparisons"):
            trial.select(receipts)

    def test_closed_trial_prevents_more_search_and_another_confirmation(self):
        self.root.mkdir()
        (self.root / "selection.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "closed"):
            trial.propose(self.root, {})
        with self.assertRaisesRegex(ValueError, "closed"):
            trial.confirm(self.root, {})
        with self.assertRaisesRegex(ValueError, "closed"):
            trial.retry_baseline(self.root)
        self.assertFalse((self.root / "confirmation").exists())

    def test_holdout_stays_closed_if_the_training_split_drifted(self):
        decisions = [{"kind": "decision", "evaluation_id": i} for i in range(1, 4)]

        def pair(root, n):
            receipt = {"candidate": trial.reference(f"exp{n:03d}", "oof"),
                       "control": trial.reference(trial.CONTROL, "oof"),
                       "checks": {"metric_gain": "fail"}, "reason_codes": ["BELOW_MINIMUM_EFFECT"]}
            return receipt, {"control": {"manifest": {"data_sha256": "stale"}}}

        with patch.object(trial, "discovery") as discovery, \
                patch.object(trial, "verified_comparison_evidence", side_effect=pair):
            discovery.return_value.entries.return_value = decisions
            discovery.return_value.spec.name = "Digits discovery"
            with self.assertRaisesRegex(ValueError, "discovery data"):
                trial.confirm(self.root, {})
        self.assertFalse((self.root / "selection.json").exists())
        self.assertFalse((self.root / "confirmation").exists())
