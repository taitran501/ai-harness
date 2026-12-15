"""Evidence-backed repeat signals for the research bridge."""
from __future__ import annotations

import re

from harness.artifacts import digest


def mechanism_id(value):
    """An optional stable, task-local name for a mechanism across implementations."""
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,79}", value.strip().lower()):
        raise ValueError("mechanism_id must be a slug of 1 to 80 letters, digits, dots, hyphens or underscores")
    return value.strip().lower()


def repeat_signatures(execution):
    """Keep all other execution settings fixed, including resolved defaults."""
    runtime = execution.get("runtime", {})
    model = execution.get("model") or {}
    if not isinstance(model, dict):
        model = {}
    params = model.get("params")
    return {
        "without_seed": digest({**execution, "runtime": {k: v for k, v in runtime.items() if k != "seed"}}),
        "without_params": digest({**execution, "model": {k: v for k, v in model.items() if k != "params"}}),
        "params": {k: (digest(v), type(v) in (int, float)) for k, v in params.items()}
                  if isinstance(params, dict) else {},
    }


def _tuning_axis(params, prior):
    """Only one changed numeric scalar qualifies. Never infer a sweep from a model name."""
    if not isinstance(params, dict) or not isinstance(prior, dict) or params.keys() != prior.keys():
        return None
    changed = [k for k in params if params[k] != prior[k]]
    if len(changed) == 1:
        key = changed[0]
        if isinstance(key, str) and params[key][1] and prior[key][1]:
            return key
    return None


def novelty_review(execution, fingerprint, entries, runs, insight_id, reason):
    insights = {entry["id"]: entry for entry in entries if entry["kind"] == "insight"}
    insight = insights.get(insight_id, {})
    mechanism = insight.get("mechanism_id")
    signatures = repeat_signatures(execution)
    exact, seeds, reuse, wording, tuning = [], [], [], [], {}
    words = re.findall(r"\w+", insight.get("mechanism", "").casefold())
    for run in reversed(runs):
        exp_id = run["exp_id"]
        prior = insights.get(run.get("insight_id"), {})
        if mechanism and prior.get("mechanism_id") == mechanism:
            reuse.append(exp_id)
        elif words and words == re.findall(r"\w+", prior.get("mechanism", "").casefold()):
            wording.append(exp_id)
        if run["fingerprint"] == fingerprint:
            exact.append(exp_id)
            continue
        other = run["repeat_signatures"]
        if signatures["without_seed"] == other["without_seed"]:
            seeds.append(exp_id)
        if signatures["without_params"] == other["without_params"]:
            key = _tuning_axis(signatures["params"], other["params"])
            if key:
                # Replicates of one value do not establish a parameter sweep.
                tuning.setdefault(key, {}).setdefault(run["fingerprint"], exp_id)

    axis = max(tuning, key=lambda k: len(tuning[k]), default=None)
    variants = list(tuning[axis].values()) if axis else []
    if exact:
        kind, matches = "replication", exact
    elif seeds:
        kind, matches = "seed_replication", seeds
    elif len(variants) >= 2:
        kind, matches = "parameter_sweep", variants
    elif reuse:
        kind, matches = "mechanism_reuse", reuse
    elif variants:
        kind, matches = "parameter_change", variants
    elif wording:
        kind, matches = "similar_mechanism_text", wording
    else:
        kind, matches = "unmatched", []
    needs_reason = bool(exact or seeds or len(variants) >= 2 or reuse)
    return {
        "kind": kind, "verified_run_ids": matches[:5], "match_count": len(matches),
        "mechanism_id": mechanism, "mechanism_run_ids": reuse[:5],
        "tuning_path": "model.params." + axis[:100] if axis else None,
        "prior_parameter_variants": len(variants),
        "requires_revisit_reason": needs_reason and not reason,
    }
