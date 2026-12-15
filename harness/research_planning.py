"""Use past comparisons to prioritize research questions without banning a family."""
from __future__ import annotations

from harness.macro_research import _machine_decision, _verified_runs, family_id


def _mechanism(insight):
    # Missing stable IDs can only match the original insight, never other
    # unspecified IDs, model-family names or similar wording.
    key = insight.get("mechanism_id")
    return ("mechanism", key) if key else ("insight", insight["id"])


def _history(insights, decisions):
    history = {}
    for decision in decisions:
        insight = insights.get(decision.get("insight_id"))
        if not insight or decision.get("outcome") not in {"rejected", "supported"}:
            continue
        receipt = decision["evaluation"]
        if receipt["outcome"] == "rejected" and "fail" not in (
            receipt["checks"]["metric_gain"], receipt["checks"]["score_target"]
        ):
            continue
        record = {
            "evaluation_id": receipt["evaluation_id"], "outcome": receipt["outcome"],
            "insight_id": insight["id"], "candidate_id": receipt["candidate"]["id"],
            "control_id": receipt["control"]["id"], "metric": receipt["metric"],
            "partition": receipt["control"]["partition"], "reason_codes": receipt["reason_codes"],
            "evaluated_at": receipt["evaluated_at"],
            "declared_lesson": str(decision.get("lesson", ""))[:240],
            "declared_revisit_when": str(decision.get("revisit_when", ""))[:240],
        }
        history.setdefault(_mechanism(insight), {})[record["evaluation_id"]] = record
    return {key: sorted(rows.values(), key=lambda r: (r["evaluated_at"], r["evaluation_id"]), reverse=True)
            for key, rows in history.items()}


def review_history(memory, entries, runs, insight_id):
    """Only explicit review exposes the researcher's interpretation of an outcome."""
    if not insight_id:
        return []
    insights = {e["id"]: e for e in entries if e["kind"] == "insight"}
    key = _mechanism(insights[insight_id])
    related = {iid for iid, insight in insights.items() if _mechanism(insight) == key}
    live = _verified_runs(runs)
    decisions = (e for e in entries if e["kind"] == "decision" and e.get("insight_id") in related
                 and _machine_decision(memory, e, live))
    return _history(insights, decisions).get(key, [])[:3]


def rank_frontier(active, entries, verified, families, lead, parent_id):
    """Rank the whole frontier before applying the requested suggestion limit."""
    insights = {e["id"]: e for e in entries if e["kind"] == "insight"}
    plans = {e["id"]: e for e in entries if e["kind"] == "probe_plan"}
    history = _history(insights, verified)
    ranked = []
    for state in active:
        insight = insights[state["insight_id"]]
        family = family_id(insight.get("family_id"))
        rule = plans.get(state["latest_plan_id"], {}).get("decision_rule")
        rule = rule if isinstance(rule, dict) else {}
        control = rule.get("control", {})
        reference = control.get("id") or parent_id
        records = history.get(_mechanism(insight), [])
        comparable = [row for row in records if reference and row["control_id"] == reference
                      and ((not rule and row["metric"]["scope"] == "primary")
                           or (rule and row["metric"] == rule["metric"]
                               and row["partition"] == control["partition"]))]
        failed = [row for row in comparable if row["outcome"] == "rejected"]
        if failed and len(failed) == len(comparable):
            priority = "review_rejection"
        elif comparable:
            priority = "mixed_evidence" if failed else "prior_support"
        elif family != "unclassified" and families[family]["run_count"] == 0:
            priority = "reviewed_direction" if family == lead else "untested_family"
        else:
            priority = "open_question"
        summary = {"priority": priority, "family_id": family, "mechanism_id": insight.get("mechanism_id"),
                   "control_id": reference, "prior_rejections": len(failed),
                   "evaluation_ids": [row["evaluation_id"] for row in (failed or comparable)[:3]]}
        ranked.append({**state, "planning": summary})
    order = {"reviewed_direction": 0, "untested_family": 1, "review_rejection": 3}
    return sorted(ranked, key=lambda row: order.get(row["planning"]["priority"], 2))
