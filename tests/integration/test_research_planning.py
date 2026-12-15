"""Agent behavior after restart with verified, stale and merely declared outcomes."""
import json
import shutil
import unittest
from unittest.mock import patch

from harness.agent_bridge import AgentBridge
from harness.decision_rules import reserve_comparison_slot
from harness.macro_research import load_memory
from harness.project import HarnessProject
from tests.fixtures import make_submission_evidence, rule_document, workspace_with_verified_pair


class ResearchPlanningTests(unittest.TestCase):
    def setUp(self):
        self.root, _ = workspace_with_verified_pair()
        self.addCleanup(shutil.rmtree, self.root)
        self.project = HarnessProject.discover(self.root)
        self.memory = load_memory(self.project)

    def insight(self, name, mechanism="loss-weight", family="optimization"):
        return self.memory.record_insight(title=name, observation="Recall gap", mechanism=name,
            next_action=f"Probe {name}", family_id=family, mechanism_id=mechanism)

    def plan(self, insight, name):
        return self.memory.plan_probe(insight_id=insight["id"], control="control", intervention=name,
            expected_observation="Reduced errors", alternative_explanation="Variance",
            decision_rule=rule_document(name), budget="One run", stop_rule="One run")

    def decide(self, name="candidate", supported=False):
        insight = self.insight(name)
        plan = self.plan(insight, name)
        cfg = dict(experiment=dict(id=name), validation=dict(partition="oof"), research=dict(
            insight_id=insight["id"], probe_plan_id=plan["id"], decision_rule_id=plan["rule_id"]))
        reserve_comparison_slot(self.project, self.memory.spec, cfg)
        make_submission_evidence(self.root, name, cfg=cfg, labels=None if supported else [0] * 40)
        return self.memory.record_decision(insight_id=insight["id"], rule_id=plan["rule_id"],
            candidate_evidence=dict(kind="full_run", id=name, partition="oof"),
            conclusion="Compared with the control", lesson="Researcher interpretation", next_action="Review",
            revisit_when="Only after a label audit")

    def suggest(self, parent="control", limit=5):
        bridge = AgentBridge(self.root)
        with patch.object(bridge, "_new_journal") as journal:
            journal.return_value.nodes = {}
            journal.return_value.recommend_next_branch.return_value = {"parent_id": parent}
            return bridge._suggest_next_interventions(limit)

    def test_restart_moves_renamed_repeat_to_review_and_surfaces_deep_frontier(self):
        decision = self.decide()
        retry = self.insight("Renamed penalty")
        self.plan(retry, "transfer")
        for i in range(4):
            self.insight(f"Learning rate {i}", "learning-rate")
        fresh = self.insight("Revisit labels", "label-audit", "target")
        self.assertEqual(len(self.memory.context()["research_frontier"]), 3)
        result = self.suggest(limit=1)
        self.assertEqual(result["suggestions"][0]["insight_id"], fresh["id"])
        self.assertEqual(result["review_queue"][0]["planning"]["evaluation_ids"], [decision["evaluation_id"]])
        self.assertNotIn("Researcher interpretation", json.dumps(result))
        self.assertEqual(len(self.suggest()["suggestions"]), 2)
        review = load_memory(self.project).review({"research": {"insight_id": retry["id"]}})
        history = review["novelty"]["prior_comparisons"]
        self.assertEqual(history[0]["evaluation_id"], decision["evaluation_id"])
        self.assertEqual(history[0]["declared_revisit_when"], "Only after a label audit")
        self.assertEqual(history[0]["outcome"], "rejected")

    def test_control_change_or_mixed_evidence_keeps_mechanism_available(self):
        self.decide()
        self.insight("Another probe")
        self.assertEqual(self.suggest("different")["review_queue"], [])
        self.decide("second", supported=True)
        result = self.suggest()
        self.assertEqual(result["review_queue"], [])
        self.assertEqual(result["suggestions"][0]["planning"]["priority"], "mixed_evidence")

    def test_manual_rejection_and_execution_failure_never_count_as_negative_results(self):
        old = self.insight("Manual")
        self.memory.record_decision(insight_id=old["id"], outcome="rejected", conclusion="I think it failed",
            lesson="No measurement", next_action="Repeat", revisit_when="After validation")
        crash = self.insight("Crashed")
        self.memory.record_execution("run_smoke_test", "FAILED", "Out of memory", insight_id=crash["id"])
        retry = self.insight("Retry")
        result = self.suggest()
        self.assertEqual(result["suggestions"][0]["insight_id"], retry["id"])
        self.assertEqual(result["suggestions"][0]["planning"]["prior_rejections"], 0)
        self.assertEqual([row["status"] for row in result["review_queue"]], ["needs_diagnosis"])

    def test_lost_slot_or_index_cannot_suppress_research(self):
        self.decide()
        retry = self.insight("Retry")
        self.plan(retry, "repeat")
        directory = self.project.artifacts_dir / "policy_evidence"
        for filename in ("comparison_families.json", "evaluations.json"):
            path = directory / filename
            original = path.read_text()
            state = json.loads(original)
            if "families" in state:
                state["families"]["candidate"]["slots"].clear()
            else:
                state["evaluations"].clear()
            path.write_text(json.dumps(state))
            self.assertFalse(self.suggest()["review_queue"])
            review = self.memory.review({"research": {"insight_id": retry["id"]}})
            self.assertFalse(review["novelty"]["prior_comparisons"])
            self.assertEqual(json.loads(path.read_text()), state)
            path.write_text(original)
