"""Input normalization shared by the bridge and its action handlers."""

from __future__ import annotations

import math


def parse_boolean(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Expected a boolean, got {value!r}")


def normalize_action_params(params):
    """Normalize inputs before guards and handlers consume them."""
    bool_fields = {"locked", "force", "auto_audit", "detach"}
    list_fields = {"open_questions", "insight_ids", "source_refs", "citation_audit_refs",
                   "citation_dependencies", "citation_claims", "pinned_candidates"}
    numeric_fields = {"alpha", "timeout_seconds", "poll_interval", "_deadline_seconds",
                      "maxiter", "num_thresholds", "limit", "offset", "weight", "score"}

    def normalize(value, key=""):
        if isinstance(value, dict):
            return {k: normalize(v, k) for k, v in value.items()}
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if key in bool_fields and value is not None:
            return parse_boolean(value)
        if key in list_fields and isinstance(value, str):
            return [value]
        if key in numeric_fields and isinstance(value, str):
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{key} must be finite")
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return value

    return normalize(params)
