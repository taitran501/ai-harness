"""The bridge split preserves its public API and handler implementations."""

import ast
import inspect
import subprocess
import unittest
from pathlib import Path

from harness import agent_bridge, bridge_actions
from harness.bridge import actions
from harness import bridge_hud
from harness.bridge import params as bridge_params


REPO_ROOT = Path(__file__).resolve().parents[2]
# Pre-split baseline for the byte-identity checks: the commit immediately
# before the bridge split. Pinned because HEAD already contains the split;
# advance this constant if the bridge is refactored again. Shallow clones
# without this ref skip the preservation checks instead of silently
# comparing against the wrong baseline.
PRE_SPLIT_BASELINE = "b530113"
SPLIT_COMMIT = "47d8302"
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


def definitions(source):
    return {
        node.name: node for node in ast.parse(source).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }


def source_segment(lines, node):
    start = node.lineno - 1
    if isinstance(node, ast.FunctionDef) and node.decorator_list:
        start = min([start] + [d.lineno - 1 for d in node.decorator_list])
    return "".join(lines[start:node.end_lineno])


class BridgeModuleBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.original = {
            name: self._git_show(f"{PRE_SPLIT_BASELINE}:harness/{name}.py")
            for name in ("bridge_actions", "agent_bridge")
        }

    def _git_show(self, ref):
        try:
            return subprocess.check_output(
                ["git", "show", ref], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
            ).decode("utf-8")
        except subprocess.CalledProcessError:
            return None

    def _baseline(self, name):
        if self.original[name] is None:
            self.skipTest(
                f"pre-split baseline {PRE_SPLIT_BASELINE} unavailable (shallow clone?)"
            )
        return self.original[name]

    def test_split_preserved_handler_bodies_and_live_handlers_are_covered(self):
        baseline = self._baseline("bridge_actions")
        old = definitions(baseline)["ActionHandlerMixin"]
        old_methods = {n.name: n for n in old.body if isinstance(n, ast.FunctionDef)}
        old_lines = baseline.splitlines(keepends=True)
        expected = {name for names in HANDLER_DOMAINS.values() for name in names}
        self.assertEqual(expected, set(old_methods))
        actual = set()
        for domain, names in HANDLER_DOMAINS.items():
            module = getattr(actions, "".join(part.capitalize() for part in domain.split("_")) + "ActionsMixin")
            source = (REPO_ROOT / "harness" / "bridge" / "actions" / f"{domain}.py").read_text(encoding="utf-8")
            domain_class = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
            new_methods = {n.name: n for n in domain_class.body if isinstance(n, ast.FunctionDef)}
            self.assertEqual(set(names), set(new_methods))
            # Check the historical move at the split commit. Live handlers can
            # evolve, while their domain, signature and dispatch remain covered.
            moved = self._git_show(f"{SPLIT_COMMIT}:harness/bridge/actions/{domain}.py")
            self.assertIsNotNone(moved)
            moved_class = next(n for n in ast.parse(moved).body if isinstance(n, ast.ClassDef))
            moved_methods = {n.name: n for n in moved_class.body if isinstance(n, ast.FunctionDef)}
            for name in names:
                with self.subTest(handler=name):
                    self.assertIs(getattr(module, name), getattr(bridge_actions.ActionHandlerMixin, name))
                    self.assertEqual(
                        source_segment(old_lines, old_methods[name]),
                        source_segment(moved.splitlines(keepends=True), moved_methods[name]),
                    )
                    self.assertEqual(ast.dump(old_methods[name].args), ast.dump(new_methods[name].args))
                    actual.add(name)
        self.assertEqual(expected, actual)

    def test_hud_helpers_are_preserved(self):
        baseline = self._baseline("agent_bridge")
        old = definitions(baseline)
        # As for the action handlers, verify the original move at split time
        # and keep the live helper signatures and public re-exports stable.
        moved = self._git_show(f"{SPLIT_COMMIT}:harness/bridge_hud.py")
        self.assertIsNotNone(moved)
        moved_helpers = definitions(moved)
        new = definitions((REPO_ROOT / "harness" / "bridge_hud.py").read_text(encoding="utf-8"))
        names = [
            "_render_compact_context", "_truncate_text", "_research_continuity_hud_lines",
            "_load_reconciliation_report", "_model_assets_hud_summary", "adoption_gate_lines",
        ]
        for name in names:
            with self.subTest(helper=name):
                self.assertEqual(
                    source_segment(baseline.splitlines(keepends=True), old[name]),
                    source_segment(moved.splitlines(keepends=True), moved_helpers[name]),
                )
                self.assertEqual(ast.dump(old[name].args), ast.dump(new[name].args))
                self.assertIs(getattr(bridge_hud, name), getattr(agent_bridge, name))

    def test_parameter_normalization_is_preserved(self):
        baseline = self._baseline("bridge_actions")
        old = definitions(baseline)
        new = definitions((REPO_ROOT / "harness" / "bridge" / "params.py").read_text(encoding="utf-8"))
        for name in ("parse_boolean", "normalize_action_params"):
            with self.subTest(helper=name):
                self.assertEqual(
                    source_segment(baseline.splitlines(keepends=True), old[name]),
                    source_segment((REPO_ROOT / "harness" / "bridge" / "params.py").read_text(encoding="utf-8").splitlines(keepends=True), new[name]),
                )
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
