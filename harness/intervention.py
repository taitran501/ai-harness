"""Compare preregistered intervention paths against resolved execution settings."""
import copy
from pathlib import Path

import yaml

from harness.artifacts import digest


def normalized_execution(root, spec, cfg):
    base_path = root / "configs" / "base.yaml"
    if not base_path.is_file():
        base_path = Path(__file__).parent / "defaults" / "base.yaml"
    if "resolved_runtime" in cfg:
        # A completed runner config already contains its historical defaults.
        # Do not inject today's new base settings into immutable old execution.
        # Package defaults also normalize direct UniversalRunner API calls.
        base_path = Path(__file__).parent / "defaults" / "base.yaml"
    base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}

    def merge(left, right):
        result = copy.deepcopy(left)
        for key, value in right.items():
            result[key] = merge(result[key], value) if (
                isinstance(value, dict) and isinstance(result.get(key), dict)
            ) else copy.deepcopy(value)
        return result

    resolved = merge(base, cfg)
    approach = resolved.get("experiment", {}).get("approach", "ml_classical")
    for key in ("experiment", "grounding", "assumption_register", "research", "resolved_runtime"):
        resolved.pop(key, None)
    if approach != "ml_classical":
        resolved["experiment"] = {"approach": approach}
    resolved.setdefault("runtime", {})["seed"] = spec.resolve_seed(
        resolved.get("runtime", {}).get("seed", 42))
    # Leaderboard location is reporting, not the scientific intervention.
    resolved.get("paths", {}).pop("leaderboard_path", None)
    def normalize(value):
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value
    return normalize(resolved)


def changed_settings(previous, execution):
    """Include every leaf of added or removed sections. Lists are atomic values."""
    def leaves(value, path=()):
        if isinstance(value, dict) and value:
            for key, child in value.items():
                # Prevent a literal dotted key from aliasing two nested keys.
                part = str(key).replace("\\", "\\\\").replace(".", "\\.")
                yield from leaves(child, (*path, part))
        elif path:
            yield path, digest(value)

    left, right = dict(leaves(previous)), dict(leaves(execution))
    return sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))


def intervention_contract(paths, confounder_review, ablation_plan):
    if paths is not None:
        if not isinstance(paths, list) or any(
            not isinstance(p, str) or not p.strip() or p != p.strip() or "*" in p for p in paths
        ) or len(set(paths)) != len(paths):
            raise ValueError("intervention_paths must be a list of unique exact setting paths")
        paths = sorted(paths)
    for text in (confounder_review, ablation_plan):
        if text is not None and (not isinstance(text, str) or not text.strip()):
            raise ValueError("confounder_review and ablation_plan must be nonempty text when supplied")
    if paths and len(paths) > 1 and not (confounder_review or ablation_plan):
        raise ValueError("Multiple intervention_paths require a confounder_review or ablation_plan")
    return {"paths": paths, "confounder_review": confounder_review, "ablation_plan": ablation_plan}


def assess_intervention(contract, changes):
    """Use the complete path set for admission. Only the display is truncated."""
    actual = {".".join(path) for path in changes}
    paths = contract["paths"]
    extra = actual - set(paths or [])
    missing = set(paths or []) - actual
    if paths is None:
        status = "declaration_required" if len(actual) > 1 else "undeclared"
    else:
        status = "mismatch" if extra or missing else "matched"
    return {"status": status, "allowed": status in {"matched", "undeclared"},
            "unexpected": [p[:120] for p in sorted(extra)[:12]] if status != "undeclared" else [],
            "missing": [p[:120] for p in sorted(missing)[:12]],
            "coordinated_change": len(actual) > 1}


def enforce_intervention(review):
    if not review["allowed"]:
        raise ValueError(f"INTERVENTION_MISMATCH: {review['status']}, unexpected={review['unexpected']}, "
                         f"missing={review['missing']}. Restore the declared changes or register a new "
                         "probe with exact intervention_paths and a confounder_review or ablation_plan "
                         "for coordinated changes.")
