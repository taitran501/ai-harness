"""Lossless episode alignment is separate from task-specific scoring."""

import json


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def canonical_episode(value):
    """Accept JSON arrays/objects. Never print possibly private tool arguments."""
    try:
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=_unique_keys)
        if not isinstance(value, (list, dict)):
            raise ValueError
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("Expected a finite JSON array or object with unique keys for interactive predictions") from exc
