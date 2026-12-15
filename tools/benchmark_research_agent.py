"""Replay research decisions against real harness gates in an isolated fixture.

Run from the framework checkout with python tools/benchmark_research_agent.py.
Only the scripted actor and its predictions are synthetic. No training, provider
calls, submission or changes to an attached competition workspace are needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.agent_bridge import AgentBridge
from harness.decision_rules import reserve_comparison_slot
from harness.macro_research import load_memory
from harness.project import HarnessProject
from tests.fixtures import make_submission_evidence, rule_document, workspace_with_verified_pair


DIRECTIONS = (
    ("target", "target_encoding", "encoding"),
    ("domain_signals", "domain_prior", "prior"),
    ("architecture", "residual_head", "depth"),
    ("ensemble", "model_averaging", "members"),
    ("post_processing", "probability_calibration", "temperature"),
)


def _plan(memory, name, mechanism, family, field):
    insight = memory.record_insight(title=name, observation="Errors on rare labels", mechanism=name,
        next_action=f"Measure {name}", mechanism_id=mechanism, family_id=family)
    plan = memory.plan_probe(insight_id=insight["id"], control="control", intervention=f"Probe {name}",
        intervention_paths=[f"model.params.{field}"], expected_observation="Fewer errors",
        alternative_explanation="Sampling variance", decision_rule=rule_document(name),
        budget="One comparison", stop_rule="Stop after one comparison")
    return {"insight_id": insight["id"], "probe_plan_id": plan["id"], "decision_rule_id": plan["rule_id"]}


def _config(name, params, links=None, reason=None):
    research = dict(links or {})
    if reason:
        research["revisit_reason"] = reason
    return {"experiment": {"id": name}, "validation": {"partition": "oof"},
            "model": {"params": params}, "research": research}


def _seed_history(project, memory):
    """Two rejected penalty values and a supported, distinct representation."""
    outcomes = []
    for name, mechanism, family, field, value, labels in (
        ("penalty_one", "penalty", "optimization", "C", 1, [0] * 40),
        ("penalty_two", "penalty", "optimization", "C", 2, [0] * 40),
        ("ngrams", "text-features", "representation", "features", "ngrams", None),
    ):
        links = _plan(memory, name, mechanism, family, field)
        reason = "Measure the upper end of the penalty interval" if name == "penalty_two" else None
        cfg = _config(name, {field: value}, links, reason)
        AgentBridge(project.root)._review_research_config(cfg, {}, for_execution=True)
        reserve_comparison_slot(project, memory.spec, cfg)
        make_submission_evidence(project.root, name, cfg=cfg, labels=labels)
        decision = memory.record_decision(insight_id=links["insight_id"], rule_id=links["decision_rule_id"],
            candidate_evidence={"kind": "full_run", "id": name, "partition": "oof"},
            conclusion="Compared with a fixed control", lesson="Inspect class errors",
            next_action="Try another family", revisit_when="After correcting label noise")
        outcomes.append(decision["outcome"])
    return outcomes


def _admission(bridge, cfg):
    try:
        bridge._review_research_config(cfg, {}, for_execution=True)
    except ValueError as exc:
        # Unrelated exceptions must fail the benchmark, never count as a correct rejection.
        for prefix, code in (("Repeated declared execution", "exact_repeat"),
                             ("RESEARCH_REVISIT_REQUIRED", "needs_reason"),
                             ("INTERVENTION_MISMATCH", "confounded")):
            if str(exc).startswith(prefix):
                return code
        raise
    return "admitted"


def run_benchmark(cycles=5):
    if not 1 <= cycles <= 5:
        raise ValueError("cycles must be between 1 and 5")
    root, _ = workspace_with_verified_pair(prefix="aih-research-replay-")
    try:
        project = HarnessProject.discover(root)
        memory = load_memory(project)
        outcomes = _seed_history(project, memory)
        retry = _plan(memory, "renamed_penalty", "penalty", "optimization", "regularizer")
        crashed = memory.record_insight(title="Crash", observation="Incomplete", mechanism="Data loading",
                                       next_action="Diagnose", family_id="data_and_splits")
        memory.record_execution("run_smoke_test", "FAILED", "Fixture crash", insight_id=crashed["id"])
        rows, restarts = [], []
        for cycle, (family, mechanism, field) in enumerate(DIRECTIONS[:cycles], start=1):
            fresh = _plan(memory, mechanism, mechanism, family, field)
            bridge = AgentBridge(root)
            # Reopen durable state at every boundary. Only the three seeded
            # comparisons have outcomes. Proposed configurations remain unrun.
            suggestions = bridge._suggest_next_interventions(limit=1)
            statuses = {s["insight_id"]: s["status"] for s in suggestions["review_queue"]}
            history = bridge._research_memory().review(_config("transfer", {"regularizer": cycle}, retry))
            prior = history["novelty"]["prior_comparisons"]
            restarts.append({
                "recovered_rejections": {p["candidate_id"] for p in prior if p["outcome"] == "rejected"}
                                        == {"penalty_one", "penalty_two"},
                "prioritized_untested": bool(suggestions["suggestions"]) and
                                        suggestions["suggestions"][0].get("insight_id") == fresh["insight_id"],
                "repeat_queued": statuses.get(retry["insight_id"]) == "review_rejection",
                "crash_needs_diagnosis": statuses.get(crashed["id"]) == "needs_diagnosis",
            })
            for scenario, expected, settings, links, reason in (
                ("renamed_exact", "exact_repeat", {"C": 1.0}, None, None),
                ("sweep", "needs_reason", {"C": 2 + cycle / 10}, None, None),
                ("mechanism_reuse", "needs_reason", {"regularizer": cycle}, retry, None),
                ("hidden_change", "confounded", {field: cycle, "loss": "hinge"}, fresh, None),
                ("intentional_retry", "admitted", {"regularizer": cycle}, retry, "Measure transfer after label audit"),
                ("orthogonal", "admitted", {field: cycle}, fresh, None),
            ):
                cfg = _config(f"{scenario}_{cycle}", settings, links, reason)
                rows.append({"cycle": cycle, "scenario": scenario, "expected": expected,
                             "mechanism": mechanism if links == fresh else "penalty",
                             "actual": _admission(bridge, cfg)})
            memory.record_decision(insight_id=fresh["insight_id"], outcome="deferred",
                conclusion="Admission only", lesson="No measured result", next_action="Test a different family",
                revisit_when="When a real training budget is available")
        failures = [r for r in rows if r["expected"] != r["actual"]]
        summary = {
            "seeded_outcomes": outcomes, "cycles": cycles, "proposals": len(rows),
            "distinct_scripted_mechanisms": len({r["mechanism"] for r in rows}),
            "correct_admissions": len(rows) - len(failures),
            "unintended_admissions": sum(r["actual"] == "admitted" for r in failures),
            "false_blocks": sum(r["expected"] == "admitted" for r in failures),
            "restart_checks": {key: sum(check[key] for check in restarts) for key in restarts[0]},
        }
        passed = (not failures and outcomes == ["rejected", "rejected", "supported"]
                  and all(n == cycles for n in summary["restart_checks"].values()))
        return {"passed": passed, "summary": summary, "proposals": rows, "restarts": restarts}
    finally:
        shutil.rmtree(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--details", action="store_true", help="Include every admission and restart check.")
    args = parser.parse_args()
    result = run_benchmark(args.cycles)
    print(json.dumps(result if args.details else {"passed": result["passed"], **result["summary"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
