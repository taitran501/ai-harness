"""Optional, ordered script diagnostics. Only fingerprints leave the script."""

import hashlib
import json
import os
import re
from itertools import zip_longest
from pathlib import Path

TRACE_FILE = "episode_trace.jsonl"
_STAGE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def write_episode_trace(episodes):
    """Write once inside a script run. Yield (ID, [(stage, JSON value), ...])."""
    directory = Path(os.environ["HARNESS_EXP_DIR"])
    manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "RUNNING":
        raise ValueError("Record traces only during an active run")
    seen = set()
    with (directory / TRACE_FILE).open("x", encoding="utf-8") as output:
        for episode_id, events in episodes:
            key = str(episode_id)
            if episode_id is None or not key.strip() or key in seen:
                raise ValueError("Blank or duplicate episode trace ID")
            seen.add(key)
            steps = []
            for stage, value in events:
                if not isinstance(stage, str) or not _STAGE.fullmatch(stage):
                    raise ValueError("Use a short stage name without payloads")
                raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
                steps.append([stage, hashlib.sha256(raw.encode()).hexdigest()])
            output.write(json.dumps({"id": key, "steps": steps}) + "\n")


def load_trace(run, ids):
    path = run["directory"] / TRACE_FILE
    if TRACE_FILE not in run["manifest"]["files"]:
        if path.exists():
            raise ValueError("Unsealed episode trace")
        return {}
    traces = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"id", "steps"}:
                raise ValueError("Invalid episode trace record")
            key, steps = row["id"], row["steps"]
            if not isinstance(key, str) or key not in ids or key in traces:
                raise ValueError("Unknown or duplicate episode trace ID")
            if not isinstance(steps, list) or any(
                not isinstance(step, list) or len(step) != 2
                or not all(isinstance(item, str) for item in step)
                or not _STAGE.fullmatch(step[0]) or not re.fullmatch("[0-9a-f]{64}", step[1])
                for step in steps
            ):
                raise ValueError("Malformed episode trace steps")
            traces[key] = steps
    return traces


def first_difference(left, right):
    if left is None or right is None:
        return {"status": "unavailable"}
    for index, (a, b) in enumerate(zip_longest(left, right)):
        if a != b:
            return {"status": "changed", "step": index,
                    "baseline_stage": a[0] if a else None,
                    "candidate_stage": b[0] if b else None}
    return {"status": "matched"}
