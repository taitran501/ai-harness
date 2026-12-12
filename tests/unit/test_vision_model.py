"""Unit tests for the built-in timm vision classification backbone."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

from harness.models import (
    HAS_TORCH,
    HAS_TIMM,
    TimmVisionModel,
    available_model_names,
    create_model,
)
from harness.task_spec import InputVariantSpec, SubtaskSpec


def _make_image(path: Path, color) -> None:
    Image.new("RGB", (32, 32), color).save(path)


def _build_task_spec(media_dir: Path, task_type: str = "binary_classification"):
    variant = InputVariantSpec(
        name="image",
        type="image",
        source_columns=["filepath"],
        media_dir=str(media_dir),
    )
    subtask = SubtaskSpec(
        id="target",
        task_type=task_type,
        column="label",
        classes=["cat", "dog"],
    )
    return SimpleNamespace(
        inputs_dict={"image": variant},
        subtasks={"target": subtask},
        resolve_seed=lambda: 42,
    )


def _build_frame(media_dir: Path):
    names = []
    labels = []
    colors = [(200, 30, 30), (30, 30, 200), (30, 200, 30)]
    for i in range(6):
        fname = f"img_{i}.png"
        _make_image(media_dir / fname, colors[i % len(colors)])
        names.append(fname)
        labels.append("cat" if i % 2 == 0 else "dog")
    return pd.DataFrame({"filepath": names, "label": labels})


@unittest.skipUnless(HAS_TORCH and HAS_TIMM, "torch/timm not installed")
class TimmVisionModelTests(unittest.TestCase):
    def _params(self):
        return dict(
            backbone="resnet18",
            img_size=32,
            epochs=1,
            batch_size=4,
            pretrained=False,
            augmentation=False,
            device="cpu",
        )

    def test_registry_names_and_dispatch(self):
        names = available_model_names()
        for alias in ("vision", "timm", "cnn", "image_classifier"):
            self.assertIn(alias, names)
        spec = _build_task_spec(Path(tempfile.mkdtemp()))
        model = create_model(spec, "vision", **self._params())
        self.assertIsInstance(model, TimmVisionModel)
        self.assertEqual(model.backbone, "resnet18")

    def test_unsupported_name_raises(self):
        spec = _build_task_spec(Path(tempfile.mkdtemp()))
        with self.assertRaises(ValueError):
            create_model(spec, "not_a_real_model")

    def test_non_image_variant_raises(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td)
            spec = _build_task_spec(media)
            spec.inputs_dict["image"].type = "tabular"
            model = TimmVisionModel(spec, "vision", **self._params())
            df = _build_frame(media)
            with self.assertRaises(ValueError):
                model.fit(df, "image")

    def test_regression_subtask_raises(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td)
            spec = _build_task_spec(media, task_type="regression")
            model = TimmVisionModel(spec, "vision", **self._params())
            df = _build_frame(media)
            with self.assertRaises(ValueError):
                model.fit(df, "image")

    def test_multilabel_subtask_raises(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td)
            spec = _build_task_spec(media, task_type="multilabel_classification")
            model = TimmVisionModel(spec, "vision", **self._params())
            df = _build_frame(media)
            with self.assertRaises(ValueError):
                model.fit(df, "image")

    def test_fit_predict_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td)
            spec = _build_task_spec(media)
            model = TimmVisionModel(spec, "vision", **self._params())
            df = _build_frame(media)
            out = model.fit(df, "image")
            self.assertIs(out, model)
            self.assertIn("target", model.fitted_models)
            self.assertGreater(model.num_parameters(), 0)

            preds = model.predict(df, "image")
            self.assertIn("target", preds)
            self.assertEqual(len(preds["target"]), len(df))
            self.assertEqual(list(preds["classes_target"]), ["cat", "dog"])
            proba = preds["proba_target"]
            self.assertEqual(proba.shape, (len(df), 2))
            # Softmax rows sum to ~1.
            self.assertTrue(np.allclose(proba.sum(axis=1), 1.0, atol=1e-4))
            # Predicted labels are within the declared class set.
            self.assertTrue(set(preds["target"].tolist()) <= {"cat", "dog"})

    def test_missing_image_file_raises(self):
        with tempfile.TemporaryDirectory() as td:
            media = Path(td)
            spec = _build_task_spec(media)
            model = TimmVisionModel(spec, "vision", **self._params())
            df = pd.DataFrame({"filepath": ["does_not_exist.png"], "label": ["cat"]})
            with self.assertRaises(FileNotFoundError):
                model.fit(df, "image")


@unittest.skipUnless(HAS_TORCH and HAS_TIMM, "torch/timm not installed")
class TimmVisionModelRealTaskSpecTests(unittest.TestCase):
    """End-to-end check against a REAL UniversalTaskSpec, not a mock.

    The mock-spec tests above exercise the model in isolation; this one proves
    the production path works: ``UniversalTaskSpec.from_dict`` parses an image
    input variant, ``resolve_media_paths`` resolves real files, and the runner's
    ``create_model`` -> ``fit`` -> ``predict`` contract holds.
    """

    def test_real_task_spec_fit_predict(self):
        from harness.task_spec import UniversalTaskSpec

        with tempfile.TemporaryDirectory() as td:
            media = Path(td) / "images"
            media.mkdir()
            colors = [(200, 30, 30), (30, 30, 200), (30, 200, 30), (200, 200, 30)]
            names, labels = [], []
            for i in range(8):
                fname = f"img_{i}.png"
                Image.new("RGB", (40, 40), colors[i % len(colors)]).save(media / fname)
                names.append(fname)
                labels.append("cat" if i % 2 == 0 else "dog")
            df = pd.DataFrame({"filepath": names, "label": labels})

            spec = UniversalTaskSpec.from_dict({
                "task": {
                    "name": "vision_integration",
                    "modality": "vision",
                    "task_type": "binary_classification",
                    "primary_metric": "accuracy",
                    "inputs": [
                        {"name": "image", "type": "image",
                         "source_columns": ["filepath"], "media_dir": str(media)},
                    ],
                    "subtasks": [
                        {"id": "target", "task_type": "binary_classification",
                         "column": "label", "classes": ["cat", "dog"]},
                    ],
                    "validation": {"num_folds": 2},
                }
            })
            self.assertEqual(spec.inputs_dict["image"].type, "image")

            model = create_model(
                spec, "vision", backbone="resnet18", img_size=32, epochs=1,
                batch_size=4, pretrained=False, augmentation=False, device="cpu",
            )
            model.fit(df, "image")
            preds = model.predict(df, "image")

            self.assertEqual(preds["target"].shape, (8,))
            self.assertEqual(preds["proba_target"].shape, (8, 2))
            self.assertEqual(list(preds["classes_target"]), ["cat", "dog"])
            self.assertTrue(np.allclose(preds["proba_target"].sum(axis=1), 1.0, atol=1e-4))
            self.assertTrue(set(preds["target"].tolist()) <= {"cat", "dog"})


if __name__ == "__main__":
    unittest.main()