"""Research plans must agree with the configuration that actually runs."""
import json
import shutil
import unittest
from unittest.mock import patch

import yaml

from harness.agent_bridge import AgentBridge
from harness.artifacts import sha256
from harness.decision_rules import (
    evaluate_decision_rule, load_registration, policy_directory, prepare_remote_research,
    register_decision_rule, reserve_comparison_slot, validate_remote_research_capsule,
)
from harness.macro_research import load_memory
from harness.project import HarnessProject
from tests.fixtures import make_submission_evidence, rule_document, workspace_with_verified_pair


class InterventionVerification(unittest.TestCase):
    def setUp(self):
        self.root, _ = workspace_with_verified_pair()
        self.addCleanup(shutil.rmtree, self.root)
        self.project = HarnessProject.discover(self.root)
        self.memory = load_memory(self.project)
        self.spec = self.memory.spec
        self.directory = policy_directory(self.project)
        self.cfg = {"experiment": {"id": "candidate"}, "validation": {"partition": "oof"},
                    "model": {"params": {"features": "ngrams", "loss": "cross_entropy"}}}

    def register(self, **kwargs):
        reg = register_decision_rule(rule_document(), project=self.project, task_spec=self.spec, **kwargs)
        self.cfg["research"] = {"decision_rule_id": reg["rule_id"]}
        return reg

    def slots(self):
        state = json.loads((self.directory / "comparison_families.json").read_text())
        return state["families"]["fixture-family"]["slots"]

    def test_declared_loss_cannot_hide_feature_change_before_reservation(self):
        insight = self.memory.record_insight(title="Loss", observation="Poor recall", mechanism="Loss weighting",
                                             next_action="Probe one setting")
        bridge = AgentBridge(self.root)
        _, response = bridge.execute_action("plan_research_probe", params=dict(
            insight_id=insight["id"], control="control", intervention="Change loss only",
            intervention_paths=["model.params.loss"], expected_observation="Recall improves",
            alternative_explanation="Changed feature representation", budget="One run", stop_rule="After one",
            decision_rule=rule_document()))
        self.assertEqual(response.status, "SUCCESS", response.summary)
        plan = response.data
        self.cfg["research"] = {"insight_id": insight["id"], "probe_plan_id": plan["id"],
                                "decision_rule_id": plan["rule_id"], "revisit_reason": "Intentional repeat"}
        review = load_memory(self.project).review(self.cfg)["change_review"]
        self.assertFalse(self.memory.review(self.cfg, for_execution=True)["allowed"])
        self.assertTrue(review["potential_confounders"])
        self.assertEqual(review["intervention"]["unexpected"], ["model.params.features"])
        self.assertTrue(review["intervention"]["coordinated_change"])
        self.assertNotIn("ngrams", json.dumps(review))
        config_path = self.root / "configs/candidate.yaml"
        config_path.write_text(yaml.safe_dump(self.cfg))
        with patch("harness.resource_ledger.reserve") as reserve:
            _, blocked = bridge.execute_action("run_full_validation", params={"config_path": "configs/candidate.yaml"},
                                                user_approved=True)
            self.assertIn("INTERVENTION_MISMATCH", blocked.summary)
            reserve.assert_not_called()
        with self.assertRaisesRegex(ValueError, "INTERVENTION_MISMATCH"):
            prepare_remote_research(self.project, "configs/candidate.yaml")
        self.assertFalse((self.root / ".ai-harness/research_execution/candidate.json").exists())
        with self.assertRaisesRegex(ValueError, "INTERVENTION_MISMATCH"):
            reserve_comparison_slot(self.project, self.spec, self.cfg)
        with patch.dict(self.cfg["research"], {"decision_rule_id": None}):
            with self.assertRaisesRegex(ValueError, "INTERVENTION_PLAN_LINK"):
                reserve_comparison_slot(self.project, self.spec, self.cfg)
            with self.assertRaisesRegex(ValueError, "INTERVENTION_PLAN_LINK"):
                prepare_remote_research(self.project, config_path, effective_config=self.cfg)
        self.assertFalse(self.slots())
        self.cfg["model"]["params"].pop("features")
        slot = reserve_comparison_slot(self.project, self.spec, self.cfg)
        self.assertEqual(slot["index"], 1)
        make_submission_evidence(self.root, "candidate", cfg=self.cfg)
        result = evaluate_decision_rule(rule_document(), dict(kind="full_run", id="candidate", partition="oof"),
            registration=load_registration(self.project, plan["rule_id"]), project=self.project, task_spec=self.spec)
        self.assertEqual(result["outcome"], "supported", result)

    def test_multiple_changes_need_prospective_review_even_within_one_section(self):
        paths = ["model.params.features", "model.params.loss"]
        with self.assertRaisesRegex(ValueError, "confounder_review"):
            self.register(intervention_paths=paths)
        self.register()
        with self.assertRaisesRegex(ValueError, "declaration_required"):
            reserve_comparison_slot(self.project, self.spec, self.cfg)
        self.assertFalse(self.slots())
        self.register(intervention_paths=paths, ablation_plan="Run loss-only and features-only controls")
        self.assertEqual(self.memory.review(self.cfg)["change_review"]["intervention"]["status"], "matched")
        reserve_comparison_slot(self.project, self.spec, self.cfg)

    def test_complete_diff_checks_missing_and_unexpected_paths_past_display_limit(self):
        keys = [f"setting_{i:02}" for i in range(13)]
        self.register(intervention_paths=["model.params." + k for k in keys],
                      confounder_review="All fields are coordinates of one transformation")
        self.cfg["model"]["params"] = dict.fromkeys(keys[:-1] + ["unexpected"], 1)
        diff = self.memory.review(self.cfg)["change_review"]
        self.assertEqual(len(diff["changed_paths"]), 12)
        self.assertEqual(diff["intervention"]["missing"], ["model.params.setting_12"])
        self.assertEqual(diff["intervention"]["unexpected"], ["model.params.unexpected"])
        with self.assertRaisesRegex(ValueError, "setting_12"):
            reserve_comparison_slot(self.project, self.spec, self.cfg)
        self.assertFalse(self.slots())

    def test_literal_dotted_keys_do_not_alias_nested_paths(self):
        self.register(intervention_paths=["model.params.loss"])
        del self.cfg["model"]
        self.cfg["model.params.loss"] = "new"
        with self.assertRaisesRegex(ValueError, "INTERVENTION_MISMATCH"):
            reserve_comparison_slot(self.project, self.spec, self.cfg)

    def test_empty_declaration_detects_execution_approach_but_ignores_narrative(self):
        self.register(intervention_paths=[])
        del self.cfg["model"]
        self.cfg["experiment"].update(approach="script", hypothesis="Change only the implementation")
        with self.assertRaisesRegex(ValueError, "experiment.approach"):
            reserve_comparison_slot(self.project, self.spec, self.cfg)
        del self.cfg["experiment"]["approach"]
        self.assertEqual(reserve_comparison_slot(self.project, self.spec, self.cfg)["index"], 1)

    def test_historical_registration_without_contract_remains_readable(self):
        reg = self.register()
        del reg["intervention_contract"]
        (self.directory / (reg["rule_id"] + ".json")).write_text(json.dumps(reg))
        path = self.directory / "comparison_families.json"
        history = json.loads(path.read_text())
        del history["families"]["fixture-family"]["intervention_digests"]
        path.write_text(json.dumps(history))
        self.assertEqual(load_registration(self.project, reg["rule_id"]), reg)
        self.assertIsNone(reserve_comparison_slot(self.project, self.spec, self.cfg)["intervention_sha256"])

    def test_registration_cannot_late_edit_or_remove_declaration(self):
        reg = self.register(intervention_paths=["model.params.loss"])
        path = self.directory / (reg["rule_id"] + ".json")
        reg["intervention_contract"]["paths"].append("model.params.features")
        for remove in (False, True):
            if remove:
                del reg["intervention_contract"]
            path.write_text(json.dumps(reg))
            with self.assertRaisesRegex(ValueError, "contract changed"):
                reserve_comparison_slot(self.project, self.spec, self.cfg)
        self.assertFalse(self.slots())

    def test_remote_effective_drift_fails_before_training_and_after_import(self):
        reg = self.register(intervention_paths=["model.params.loss"])
        del self.cfg["model"]["params"]["features"]
        path = self.root / "configs/candidate.yaml"
        path.write_text(yaml.safe_dump(self.cfg))
        prepare_remote_research(self.project, path)
        drift = {**self.cfg, "model": {"params": {"loss": "another_loss"}}, "resolved_runtime": {"seed": 42}}
        with patch.dict("os.environ", {"AI_HARNESS_REMOTE_KERNEL": "1"}):
            with self.assertRaisesRegex(ValueError, "intervention binding mismatch"):
                validate_remote_research_capsule(self.project, path, drift)
        folder = make_submission_evidence(self.root, "candidate", cfg=drift)
        manifest_path = folder / "artifact_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["config_sha256"] = sha256(path)
        manifest_path.write_text(json.dumps(manifest))
        result = evaluate_decision_rule(rule_document(), dict(kind="full_run", id="candidate", partition="oof"),
            registration=reg, project=self.project, task_spec=self.spec)
        self.assertFalse(result["preregistered"])
        self.assertIn("NOT_PREREGISTERED", result["reason_codes"])
