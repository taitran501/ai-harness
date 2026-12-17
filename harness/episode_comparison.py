"""Read-only, bounded comparison of sealed OOF evidence."""

import math
from collections import Counter
from statistics import fmean

from harness.artifacts import digest
from harness.decision_rules import resolve_evidence
from harness.episode_trace import first_difference, load_trace
from harness.structured_predictions import canonical_episode


def _scores(run, spec, ids):
    """Only decompose a score if the verified scorer supports that interpretation."""
    values = run["episode_scores"]
    if values is not None:
        if not isinstance(values, dict) or set(values) != set(ids):
            raise ValueError("Scorer episode_scores must be keyed by all string validation IDs")
        scores = [values[key] for key in ids]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in scores):
            raise ValueError("Episode scores must be finite numbers")
        source = "scorer"
    elif (spec.primary_metric == "accuracy" and len(spec.subtasks) == 1
          and not run["manifest"].get("custom_scorer_sha256")
          and run["context"].plugin_id == "default"):
        target, sub = next(iter(spec.subtasks.items()))
        if sub.condition or sub.task_type not in {"binary_classification", "multiclass_classification"}:
            return None, None
        from harness.evaluation import _normalize_class_array
        actual = _normalize_class_array(run["truth"][sub.column or target].to_numpy())
        predicted = _normalize_class_array(run["frame"][f"pred_{target}"].to_numpy())
        scores = (actual == predicted).astype(int).tolist()
        source = "accuracy"
    else:
        return None, None
    if not math.isclose(fmean(scores), run["score"], abs_tol=1e-9, rel_tol=1e-6):
        raise ValueError("Mean episode score disagrees with verified primary score")
    return scores, source


def verified_pair(project, spec, baseline, candidate, partition):
    if partition not in {"oof", "confirmation"}:
        raise ValueError("Expected oof or confirmation partition")
    if baseline == candidate:
        raise ValueError("Select two distinct experiments")
    runs = []
    for exp_id in (baseline, candidate):
        if (not isinstance(exp_id, str) or not exp_id.strip() or exp_id in {".", ".."}
                or any(c in exp_id for c in "/\\:") or (project.artifacts_dir / exp_id).is_symlink()):
            raise ValueError("Expected a workspace experiment ID")
        runs.append(resolve_evidence(
            {"kind": "full_run", "id": exp_id, "partition": partition},
            project=project, task_spec=spec, include_episode_scores=True))
    a, b = runs
    if a["identity"] != b["identity"]:
        mismatches = sorted(k for k in a["identity"] if a["identity"][k] != b["identity"].get(k))
        raise ValueError("Incomparable evidence: " + ", ".join(mismatches))
    ids = a["truth"][spec.id_column].map(str).tolist()
    if not ids or any(not k.strip() for k in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique nonempty episode IDs")
    for run in runs:
        if run["frame"][spec.id_column].map(str).tolist() != ids:
            raise ValueError("Episode IDs are not aligned")
        run["scores"], run["score_source"] = _scores(run, spec, ids)
    if a["score_source"] != b["score_source"]:
        raise ValueError("Inconsistent episode scoring across runs")
    return a, b, ids


def _output_changes(spec, a, b):
    def outputs(run):
        return {col for col in run["frame"] if col.startswith(("pred_", "proba_"))}
    columns = outputs(a)
    if not columns or columns != outputs(b):
        raise ValueError("Prediction columns differ across runs")
    changes = {}
    for col in sorted(columns):
        x, y = a["frame"][col], b["frame"][col]
        sub = spec.subtasks.get(col[5:]) if col.startswith("pred_") else None
        if getattr(sub, "task_type", None) == "interactive_agent" or col.startswith("proba_") and str(x.iloc[0]).lstrip().startswith("["):
            x, y = x.map(canonical_episode), y.map(canonical_episode)
        changes[col] = x.ne(y).to_numpy()
    return changes


def compare_experiments(project, spec, baseline, candidate, *, partition="oof",
                        episode_id=None, offset=0, limit=10):
    if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or offset < 0:
        raise ValueError("Expected nonnegative offset and limit between 1 and 100")
    a, b, ids = verified_pair(project, spec, baseline, candidate, partition)
    keys = set(ids)
    if episode_id is not None and str(episode_id) not in keys:
        raise ValueError("Unknown validation episode ID")
    left, right = load_trace(a, keys), load_trace(b, keys)
    changes = _output_changes(spec, a, b)
    direction = 1 if spec.direction == "maximize" else -1
    report = {
        "baseline": baseline, "candidate": candidate, "partition": partition, "matched": len(ids),
        "identity_sha256": digest(a["identity"]),
        "evidence_sha256": {"baseline": a["evidence_sha256"], "candidate": b["evidence_sha256"]},
        "primary_metric": spec.primary_metric, "direction": spec.direction,
        "baseline_score": a["score"], "candidate_score": b["score"],
        "gain": direction * (b["score"] - a["score"]),
        "episode_score_source": a["score_source"],
    }
    totals, traces, stages = Counter(), Counter(), Counter()
    samples = []
    changed = 0
    for i, key in enumerate(ids):
        outputs = [col for col, mask in changes.items() if mask[i]]
        changed += bool(outputs)
        diff = first_difference(left.get(key), right.get(key))
        traces[diff["status"]] += 1
        if diff["status"] == "changed":
            stages[diff["baseline_stage"] or diff["candidate_stage"]] += 1
        row = {"episode_id": key, "changed_outputs": outputs, "trace": diff}
        if a["scores"] is not None:
            x, y = a["scores"][i], b["scores"][i]
            gain = direction * (y - x)
            outcome = "improved" if gain > 0 else "regressed" if gain < 0 else "tied"
            totals[outcome] += 1
            row.update(baseline_score=x, candidate_score=y, gain=gain, outcome=outcome)
        if episode_id is not None:
            if key == str(episode_id):
                report["episode"] = row
        elif offset <= i < offset + limit:
            samples.append(row)
    report.update(changed_predictions=changed, trace_coverage=dict(traces),
                  first_difference_by_stage=dict(stages.most_common(25)),
                  outcomes={k: totals[k] for k in ("improved", "regressed", "tied")} if totals else None)
    if episode_id is None:
        report.update(episodes=samples, offset=offset, next_offset=offset + limit if offset + limit < len(ids) else None)
    return report
