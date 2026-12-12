"""Structural integrity tests for the split bridge layer.

The bridge split (PR #141) was verified byte-for-byte against the pre-split
baseline at review time. That preservation check was a one-time proof, not an
ongoing invariant: handler bodies legitimately evolve, so pinning them to a
historical baseline would block every future change. These tests instead guard
the durable contract — every typed action is covered by a domain handler, the
handlers dispatch on the shared mixin, the HUD/parameter helpers are re-exported
from their new modules, the public import paths keep working, and the dispatch
exception boundary is intact.
"""

import ast
import inspect
import subprocess
import unittest
from pathlib import Path

from harness import agent_bridge, bridge_actions
from harness import bridge_hud
from harness.bridge import actions
from harness.bridge import params as bridge_params


REPO_ROOT = Path(__file__).resolve().parents[2]
HANDLER_DOMAINS = {
    "model_assets": ["_handle_model_assets_group"],
    "research": ["_handle_research_memory_group", "_handle_suggest_next_interventions"],
    "workspace": [
        "_handle_update_workspace_settings", "_handle_update_task_contract",
        "_handle_write_experiment_config", "_handle_confirm_task_spec",
        "_handle_bootstrap_task",
    ],
    "data": [
        "_handle_run_eda", "_handle_record_phase_output",
        "_handle_inspect_data_readiness", "_handle_confirm_data_risks",
    ],
    "experiments": [
        "_handle_establish_baseline_anchor", "_handle_inspect_experiment",
        "_handle_inspect_diagnostics", "_handle_create_experiment",
        "_handle_run_smoke_test", "_handle_run_probe",
        "_handle_run_full_validation", "_handle_get_next_experiment_id",
    ],
    "cloud": ["_handle_inspect_cloud_job_or_wait_cloud_job"],
    "candidates": [
        "_handle_synthesize_candidate_or_promote_candidate_or_build_ensemble",
        "_handle_register_external_prediction", "_handle_optimize_blend",
        "_handle_optimize_threshold", "_handle_generate_microdose_probe",
    ],
    "submissions": [
        "_handle_prepare_submission", "_handle_preserve_submission",
        "_handle_record_external_score",
    ],
    "endgame": [
        "_handle_freeze_candidate", "_handle_emergency_unfreeze",
        "_handle_finalize_competition",
    ],
}


class BridgeModuleBoundaryTests(unittest.TestCase):
    def test_handlers_are_covered_and_dispatched(self):
        expected = {name for names in HANDLER_DOMAINS.values() for name in names}
        actual = set()
        for domain, names in HANDLER_DOMAINS.items():
            module = getattr(
                actions, "".join(part.capitalize() for part in domain.split("_")) + "ActionsMixin"
            )
            source = (REPO_ROOT / "harness" / "bridge" / "actions" / f"{domain}.py").read_text(
                encoding="utf-8"
            )
            domain_class = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
            new_methods = {n.name: n for n in domain_class.body if isinstance(n, ast.FunctionDef)}
            self.assertEqual(set(names), set(new_methods))
            for name in names:
                with self.subTest(handler=name):
                    self.assertIs(
                        getattr(module, name), getattr(bridge_actions.ActionHandlerMixin, name)
                    )
                    actual.add(name)
        self.assertEqual(expected, actual)

    def test_hud_helpers_are_reexported(self):
        for name in (
            "_render_compact_context", "_truncate_text", "_research_continuity_hud_lines",
            "_load_reconciliation_report", "_model_assets_hud_summary", "adoption_gate_lines",
        ):
            with self.subTest(helper=name):
                self.assertTrue(callable(getattr(bridge_hud, name)))
                self.assertIs(getattr(bridge_hud, name), getattr(agent_bridge, name))

    def test_parameter_helpers_are_reexported(self):
        for name in ("parse_boolean", "normalize_action_params"):
            with self.subTest(helper=name):
                self.assertTrue(callable(getattr(bridge_params, name)))
                self.assertIs(getattr(bridge_params, name), getattr(bridge_actions, name))

    def test_public_imports_and_dispatch_contract(self):
        self.assertIs(bridge_actions.ActionHandlerMixin, agent_bridge.ActionHandlerMixin)
        self.assertIs(agent_bridge.ActionHandlerMixin, agent_bridge.AgentBridge.__bases__[0])
        self.assertIs(agent_bridge.AgentBridge._ACTION_REGISTRY, agent_bridge.typed_actions)
        self.assertEqual(agent_bridge.HANDLERS, agent_bridge.typed_actions)
        registry = agent_bridge.AgentBridge._TYPED_ACTION_HANDLER_NAMES
        self.assertEqual(len(registry), len(agent_bridge.typed_actions))
        for action, name in registry.items():
            with self.subTest(action=action):
                self.assertTrue(callable(getattr(agent_bridge.AgentBridge, name)))
                self.assertEqual(inspect.signature(getattr(agent_bridge.AgentBridge, name)).parameters.keys(), {
                    "self", "call", "session", "journal", "sub_mgr", "act", "params", "t0",
                })
        for name, attribute in (
            ("harness.agent", "AgentBridge"),
            ("harness.agent.actions", "ActionHandlerMixin"),
            ("harness.bridge.actions", "ExperimentsActionsMixin"),
            ("harness.bridge_hud", "adoption_gate_lines"),
            ("harness.bridge.params", "normalize_action_params"),
        ):
            with self.subTest(module=name):
                self.assertTrue(callable(getattr(__import__(name, fromlist=[attribute]), attribute)))

    def test_fresh_imports_do_not_need_the_compatibility_facades(self):
        code = "\n".join((
            "import sys",
            "import harness.bridge.actions",
            "import harness.bridge.params",
            "import harness.bridge_hud",
            "assert not any(n.startswith('harness.bridge_actions') for n in sys.modules)",
            "assert not any(n.startswith('harness.agent_bridge') for n in sys.modules)",
        ))
        result = subprocess.run(["python", "-B", "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")

    def test_dispatch_exception_boundary_is_unchanged(self):
        from harness.bridge_common import ActionObservation, TypedActionCall

        class FailingHandler(agent_bridge.AgentBridge):
            def _handle_inspect_experiment(self, *args):
                raise ValueError("handler failure")

        bridge = FailingHandler()
        bridge._TYPED_ACTION_HANDLER_NAMES = {"inspect_experiment": "_handle_inspect_experiment"}
        call = TypedActionCall(step_index=1, action="inspect_experiment", approval_tier="AUTO")
        observation = bridge._dispatch_typed_action(call, None, None, None)
        self.assertEqual(observation.status, "FAILED")
        self.assertEqual(observation.summary, "Action 'inspect_experiment' raised exception: handler failure")
        self.assertIsInstance(observation, ActionObservation)


if __name__ == "__main__":
    unittest.main()