import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from harness.candidate_preflight import run_candidate_preflight, validate_candidate_pitch
from harness.onboarding import attach_local
from harness.oof_revalidation import build_variant_predictions
from harness.project import attach_project, MANIFEST_RELATIVE_PATH
from harness.task_spec import load_active_task_spec
from tests.fixtures import make_workspace


class InteractivePreflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        skills = patch.dict(os.environ, {"GEMINI_SKILLS_DIR": str(self.root / "isolated")})
        skills.start()
        self.addCleanup(skills.stop)
        self.task = {"task": {
            "name": "Episode test", "task_type": "interactive_agent",
            "id_column": "id", "primary_metric": "episode_score",
            "subtasks": {"tool_calls": {"column": "label", "task_type": "interactive_agent"}},
        }}
        _, self.config = make_workspace(task=self.task, root_path=self.root, with_train_file=False)
        self.frame = pd.DataFrame({"id": ["01", "1", "NA"], "pred_tool_calls": [
            "[]", '{"a":1, "b":true}', '[{"name":"x"},{"name":"y"}]']})
        self.frame.to_csv(self.root / "base.csv", index=False)

    def check(self, frame, **kwargs):
        frame.to_csv(self.root / "next.csv", index=False)
        return run_candidate_preflight(self.root, "next.csv", "base.csv", **kwargs)

    def test_attach_mapping_and_list(self):
        skill = Path(".agents/skills/harness/SKILL.md")
        generated = (self.root / skill).read_text(encoding="utf8")
        self.assertIn("tool_calls", generated)
        self.assertIn(".ai-harness/artifacts/episode-test", generated)
        for form in ("mapping", "list"):
            with self.subTest(form=form):
                dest = self.root / form
                dest.mkdir()
                if form == "list":
                    self.task["task"]["subtasks"] = [
                        {"id": "tool_calls", "task_type": "interactive_agent", "column": "label"}]
                (dest / "task.yaml").write_text(yaml.safe_dump(self.task), encoding="utf8")
                attach_local(dest, "task.yaml", None)
                self.assertEqual((dest / skill).read_text(encoding="utf8"), generated)

    def test_skill_failure_preserves_manifest(self):
        manifest = self.root / MANIFEST_RELATIVE_PATH
        original = manifest.read_bytes()
        with patch("harness.skill_injector.generate_modular_skills", side_effect=ValueError("broken")):
            for force in (True, False):
                with self.assertRaisesRegex(ValueError, "broken"):
                    attach_project(self.root, self.config, force=force)
                self.assertEqual(manifest.read_bytes(), original)
            manifest.unlink()
            with self.assertRaisesRegex(ValueError, "broken"):
                attach_project(self.root, self.config)
            self.assertFalse(manifest.exists())

    def test_ragged_predictions_aligned_structurally(self):
        frame = self.frame.iloc[::-1].copy()
        frame.loc[1, "pred_tool_calls"] = ' { "b": true, "a": 1 }'
        receipt = self.check(frame)
        self.assertEqual(receipt["verdict"], "FLAGGED_NEAR_DUPLICATE")
        self.assertEqual(receipt["similarity"]["changed_rows"], 0)
        self.assertEqual(receipt["candidate"]["semantic_hash"], receipt["incumbent"]["semantic_hash"])
        decoded = build_variant_predictions(frame, load_active_task_spec(self.config))
        self.assertEqual(decoded["pred_tool_calls"][1], {"a": 1, "b": True})
        frame.loc[2, "pred_tool_calls"] = '[{"name":"y"},{"name":"x"}]'
        receipt = self.check(frame, pred_col="pred_tool_calls")
        self.assertEqual(receipt["similarity"], {
            "method": "structured_json", "changed_rows": 1, "disagreement": 1 / 3})
        self.assertEqual(receipt["verdict"], "REQUIRES_PAIRED_GAIN")
        self.assertNotIn('"name":"x"', json.dumps(receipt))
        pitch = validate_candidate_pitch(self.root, receipt["preflight_id"])
        self.assertTrue(pitch["citation_valid"], pitch)
        self.assertFalse(pitch["allowed"])

    def test_bad_ids_and_payloads_fail_closed(self):
        for value in ("", "null", "[NaN]", "[1e999]", "false", '{"k":1,"k":2}', "bad"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite JSON"):
                self.check(self.frame.assign(pred_tool_calls=value))
        for ids in (["1", "1", "NA"], ["1", "2", "NA"], ["", "1", "NA"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.check(self.frame.assign(id=ids))
        with self.assertRaisesRegex(ValueError, "ID-aligned"):
            self.check(self.frame.drop(columns="id"))
