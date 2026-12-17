"""Retrospective checks on user-declared subsets of verified validation truth."""

import math

import numpy as np

from harness.artifacts import digest
from harness.decision_rules import _prepare_f1, paired_metric_bootstrap
from harness.episode_comparison import verified_pair
from harness.evaluation import metric_name
from harness.oof_revalidation import build_variant_predictions, score_predictions
from harness.paired_f1 import F1_METRICS
from harness.plugins import TaskPlugin


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _membership(rule, truth):
    if not isinstance(rule, dict) or set(rule) != {"name", "where", "min_units", "max_drop"}:
        raise ValueError("Each regression group needs name, where, min_units and max_drop")
    if not isinstance(rule["name"], str) or not rule["name"].strip():
        raise ValueError("Group names must be nonempty strings")
    if type(rule["min_units"]) is not int or rule["min_units"] < 2:
        raise ValueError("min_units must be an integer of at least two")
    if not _number(rule["max_drop"]) or rule["max_drop"] < 0:
        raise ValueError("max_drop must be a finite nonnegative number")
    if not isinstance(rule["where"], dict):
        raise ValueError("where must map validation truth columns to accepted values")
    mask = np.ones(len(truth), dtype=bool)
    for column, match in rule["where"].items():
        if column not in truth:
            raise ValueError(f"Unknown validation truth column: {column}")
        values = match if isinstance(match, list) else [match]
        if not values or any(not isinstance(v, (str, bool)) and not _number(v) for v in values):
            raise ValueError("Filters require scalar values or nonempty lists of scalars")
        mask &= truth[column].isin(values).to_numpy()
    return np.flatnonzero(mask)


def _metric(spec, runs, indices):
    """Keep custom IDs intact. Only resample verified additive or prepared metrics."""
    if runs[0]["scores"] is not None:
        values = [np.asarray(run["scores"], dtype=float)[indices] for run in runs]
        return values, lambda truth, frame, rows: float(np.mean(frame[rows]))

    metric = metric_name(spec.primary_metric)
    if metric not in F1_METRICS | {"mae", "rmse"} or len(spec.subtasks) != 1:
        return None
    if any(run["manifest"].get("custom_scorer_sha256")
           or type(run["plugin"]).evaluate_predictions is not TaskPlugin.evaluate_predictions
           for run in runs):
        return None
    target, sub = next(iter(spec.subtasks.items()))
    if sub.condition or sub.column_prefix or sub.weight <= 0:
        return None
    selected = []
    for run in runs:
        truth = run["truth"].iloc[indices].reset_index(drop=True)
        frame = run["frame"].iloc[indices].reset_index(drop=True)
        score = score_predictions(spec, run["plugin"], run["context"], run["cfg"], truth,
                                  build_variant_predictions(frame, spec))["primary_score"]
        selected.append(dict(run, truth=truth, frame=frame, score=score))
    if metric in F1_METRICS:
        scorer = _prepare_f1(spec, *selected)
        return ([r["frame"] for r in selected], scorer) if scorer else None

    def score_loss(truth, frame, rows):
        mean = float(np.mean(frame[rows]))
        return math.sqrt(mean) if metric == "rmse" else mean

    losses = []
    for run in selected:
        y = run["truth"][sub.column or target].to_numpy(dtype=float)
        pred = run["frame"]["pred_" + target].to_numpy(dtype=float)
        loss = np.abs(y - pred) if metric == "mae" else (y - pred) ** 2
        if not math.isclose(score_loss(None, loss, slice(None)), run["score"], abs_tol=1e-12):
            return None
        losses.append(loss)
    return losses, score_loss


def check_regressions(project, spec, baseline, candidate, groups, *, partition="oof",
                      unit_column=None, confidence_level=.95, resamples=2000, seed=42):
    """Report observed drops separately from statistical evidence and policy."""
    if not isinstance(groups, list) or not groups:
        raise ValueError("Supply a nonempty list of groups")
    if (not _number(confidence_level) or not .5 < confidence_level < 1
            or type(resamples) is not int or resamples < 1000
            or type(seed) is not int or seed < 0):
        raise ValueError("Invalid confidence level, resample count or seed")
    a, b, ids = verified_pair(project, spec, baseline, candidate, partition)
    truth = a["truth"]
    if unit_column is None:
        unit_column = spec.group_column
    if unit_column is not None and (not isinstance(unit_column, str) or unit_column not in truth
                                    or truth[unit_column].isna().any()):
        raise ValueError("Missing or incomplete unit_column in validation truth")
    sign = 1 if spec.direction == "maximize" else -1
    results = []
    names = set()
    for rule in groups:
        indices = _membership(rule, truth)
        if rule["name"] in names:
            raise ValueError("Duplicate group name")
        names.add(rule["name"])
        units = truth[unit_column].iloc[indices] if unit_column else None
        count = int(units.nunique()) if units is not None else len(indices)
        row = dict(name=rule["name"], rows=len(indices), units=count, min_units=rule["min_units"],
                   max_drop=rule["max_drop"], membership_sha256=digest([ids[i] for i in indices]),
                   status="insufficient_units", interval=None, observed_drop_exceeds_limit=None)
        results.append(row)
        if not len(indices):
            continue
        metric = _metric(spec, (a, b), indices)
        if metric is None:
            row["status"] = "unsupported_metric"
            continue
        (control, trial), scorer = metric
        x, y = (scorer(indices, values, slice(None)) for values in (control, trial))
        gain = sign * (y - x)
        boundary = -rule["max_drop"]
        row.update(baseline_score=x, candidate_score=y, gain=gain,
                   observed_drop_exceeds_limit=gain < boundary)
        if count < rule["min_units"]:
            continue
        interval = paired_metric_bootstrap(
            indices, trial, control, scorer, direction=spec.direction, confidence_level=confidence_level,
            max_comparisons=len(groups), resamples=resamples, seed=seed, groups=units, two_sided=True)
        row.update(interval=interval, status="inconclusive")
        if interval["invalid_resamples"]:
            continue
        if interval["upper_bound"] < boundary:
            row["status"] = "regression"
        elif interval["lower_bound"] >= boundary:
            row["status"] = "within_limit"
    return dict(baseline=baseline, candidate=candidate, matched=len(ids), partition=partition,
                primary_metric=spec.primary_metric, direction=spec.direction, diagnostic_only=True,
                overall_gain=sign * (b["score"] - a["score"]), unit_column=unit_column,
                confidence_level=confidence_level, comparisons=len(groups), rules_sha256=digest(groups),
                identity_sha256=digest(a["identity"]),
                evidence_sha256={"baseline": a["evidence_sha256"], "candidate": b["evidence_sha256"]},
                groups=results)
