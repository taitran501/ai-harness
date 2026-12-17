"""Replay fixed synthetic tool-call sequences. No training or provider calls."""

import csv
import json
import os
from pathlib import Path

import yaml

from harness.episode_trace import write_episode_trace
from harness.script_validation import load_validation_manifest


def main():
    directory = Path(os.environ["HARNESS_EXP_DIR"])
    cfg = yaml.safe_load(Path(os.environ["HARNESS_RUN_CONFIG"]).read_text(encoding="utf-8"))
    arm = cfg["experiment"]["id"]
    with open("dataset/replay.csv", encoding="utf-8") as source:
        replay = {row["id"]: int(row[arm]) for row in csv.DictReader(source)}
    manifest = load_validation_manifest()
    ids = [str(i) for p in manifest["partitions"] for i in p["validation_ids"]]
    with open("dataset/test.csv", encoding="utf-8") as source:
        test_ids = [row["id"] for row in csv.DictReader(source)]
    traces = []
    for filename, selected in (("oof_predictions.csv", ids), ("test_predictions.csv", test_ids)):
        with (directory / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "pred_calls"])
            for i in reversed(selected):  # Exercise ID alignment.
                calls = [{"name": "lookup", "args": {"key": "demo-key"}}] * replay[i]
                writer.writerow([i, json.dumps(calls)])
                if filename == "oof_predictions.csv":
                    steps = [("input", "demo-input"), ("output", calls), ("stop", len(calls))]
                    traces.append((i, steps))
    write_episode_trace(traces)


if __name__ == "__main__":
    main()
