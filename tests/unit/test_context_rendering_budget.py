import copy
import unittest
from unittest import mock

from harness.agent_bridge import _render_compact_context


class ContextRenderingBudgetTests(unittest.TestCase):
    def test_pair_actions_discoverable_once_two_runs_are_verified(self):
        for count in (0, 1, 2):
            output = _render_compact_context({"research_memory": {"verified_run_count": count}})
            for action in ("compare_experiments", "inspect_episode", "check_regressions"):
                self.assertEqual(action in output, count >= 2)

    def test_review_and_approval_follow_verified_state(self):
        hud = {"where_am_i": {"total_experiments": 1},
               "what_is_blocking_me": [{"code": "TASK_SPEC_REVIEW_REQUIRED"}],
               "what_should_i_do_next": {"action_id": "CONFIRM_TASK_SPEC"}}
        packet = {"competition_hud": hud, "research_memory": {"verified_run_count": 1}}
        output = _render_compact_context(packet)
        self.assertIn("Experiments: 1 / Verified full runs: 1", output)
        self.assertNotIn("0 harness experiments", output)
        self.assertIn("act --action confirm_task_spec", output)
        self.assertNotIn("--user-approved", output)
        packet["active_session"] = {"session_id": "session_a",
                                    "pending_approval_action": {"action": "confirm_task_spec"}}
        self.assertIn("approve --session-id session_a", _render_compact_context(packet))
        self.assertNotIn("act --action confirm_task_spec", _render_compact_context(packet))

    def test_missing_anchor_is_distinct_from_a_measured_zero(self):
        from harness.bridge.comparison import baseline_delta
        for direction, expected in (("maximize", .7), ("minimize", -.7)):
            delta, message = baseline_delta({"baseline_score": None}, .7, direction)
            self.assertIsNone(delta)
            self.assertNotIn("Δ", message)
            self.assertEqual(baseline_delta({"baseline_score": 0.0}, .7, direction)[0], expected)

    def test_adversarial_diagnostics_keep_sections_and_policy(self):
        huge = "🔥\ntraceback " * 100000
        packet = {"active_session": {"goal": huge, "status": "PAUSED_FOR_APPROVAL",
                                    "session_id": huge, "pending_approval_action": {"action": "prepare_submission", "rationale": huge}},
                  "gates": {"freeze_locked": True}, "execution_config": {"backend": "kaggle", "locked": True},
                  "competition_hud": {"what_is_blocking_me": [{"code": "FATAL_STATE", "severity": "fatal", "message": huge}] * 3000},
                  "parent_diagnostics_bottlenecks": [huge] * 1000,
                  "ucb_recommendation": {"diagnostic_cue": huge},
                  "recent_submissions": [{"id": huge}] * 3000,
                  "validated_incumbent": {"evidence_ref": {"id": "control"}, "score": .95, "evaluation_id": "eval1"},
                  "latest_probe": huge}
        before = copy.deepcopy(packet)
        output = _render_compact_context(packet, max_chars=4000)
        self.assertLessEqual(len(output), 4000)
        headings = ["## Objective and state", "## Active Blockers", "## Verified incumbent and metrics",
                    "## Latest probe / unresolved result", "## Next permitted actions"]
        self.assertEqual(sorted(headings, key=output.index), headings)
        for text in ("Goal:", "FATAL_STATE", "LOCKED", "PENDING USER APPROVAL", "control", "Latest probe", "truncated"):
            self.assertIn(text, output)
        self.assertNotIn("Gate-checked next", output)
        self.assertEqual(packet, before)
        self.assertEqual(output, _render_compact_context(packet, max_chars=4000))

    def test_optional_sections_unknown_evidence_and_exact_smaller_budget(self):
        output = _render_compact_context({})
        self.assertIn("Verified incumbent: unknown", output)
        self.assertIn("No unresolved result", output)
        for budget in (0, 20, 500, 4000, 8000):
            self.assertLessEqual(len(_render_compact_context({}, max_chars=budget)), min(budget, 4000))

    def test_locked_baseline_anchor_is_shown_until_an_incumbent_is_promoted(self):
        gates = {"baseline_locked": True, "baseline_exp_id": "exp_000",
                 "baseline_evidence": {"exp_id": "exp_000", "score": 0.8125, "primary_metric": "roc_auc"}}
        output = _render_compact_context({"gates": gates})
        self.assertIn("Comparable control: locked baseline anchor exp_000; metric=roc_auc; score=0.8125", output)
        self.assertNotIn("Verified incumbent: unknown", output)
        unlocked = dict(gates, baseline_locked=False)
        self.assertIn("Verified incumbent: unknown", _render_compact_context({"gates": unlocked}))
        promoted = {"gates": gates, "validated_incumbent": {"evidence_ref": {"id": "exp_004"}, "score": .9,
                                                            "primary_metric": "roc_auc", "evaluation_id": "eval1"}}
        output = _render_compact_context(promoted)
        self.assertIn("Verified incumbent: exp_004", output)
        self.assertNotIn("locked baseline anchor", output)

    def test_unresolved_gate_rejections_reach_the_hud(self):
        import json
        import tempfile
        from pathlib import Path
        from harness.agent_bridge import _recent_gate_rejections
        from harness.submission_gate import SubmissionGateError, record_gate_rejection
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".ai-harness").mkdir()
            for code in ("KERNEL_VERSION_NOT_COMPLETE", "PAYLOAD_EVIDENCE_MISMATCH"):
                record_gate_rejection(root, "comp", SubmissionGateError(code, "detail"), file_name="submission.csv",
                                      dry_run=False, exp_id="e1", kernel="o/k", kernel_version="2")
            (root / ".ai-harness/submission_gate_rejections.jsonl").open("a").write("not json\n")
            rows = _recent_gate_rejections(root)
            self.assertEqual([row["code"] for row in rows], ["KERNEL_VERSION_NOT_COMPLETE", "PAYLOAD_EVIDENCE_MISMATCH"])
            output = _render_compact_context({"recent_gate_rejections": rows})
            self.assertIn("Submission gate refused 2 recent dispatch attempt(s); last: PAYLOAD_EVIDENCE_MISMATCH", output)
            self.assertIn("never submit through raw provider APIs", output)
            event = {"event": "prepared", "competition": "comp", "timestamp": "9999-01-01T00:00:00+00:00"}
            with mock.patch("harness.dispatch_audit.read_submission_events", return_value=[event]):
                self.assertEqual(_recent_gate_rejections(root), [])
            other = dict(event, competition="other")
            with mock.patch("harness.dispatch_audit.read_submission_events", return_value=[other]):
                self.assertEqual(len(_recent_gate_rejections(root)), 2)
        self.assertNotIn("Submission gate refused", _render_compact_context({}))
        json.dumps(rows)
