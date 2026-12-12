# Built-in timm vision classification backbone

- **Date**: 2026-12-12
- **PR**: [#142](https://github.com/taitran501/ai-harness/pull/142)
- **Branch**: `feat/vision-backbone-timm`
- **Status**: open
- **Commits**: `a34d662` (feature), `c2f6026` (pre-merge audit fix)

## Why

A codebase audit (2026-12-12) found that `docs/architecture.md` and the agent
skill promise Computer Vision support ("timm ConvNeXt/Swin/ViT + spatial
augmentations"), and `harness/evaluation.py` already ships vision metrics
(dice, IoU, box-IoU), but `harness/models.py` had **no vision model** — the
built-in registry only covered tabular/text (linear + GBDT families). Any
`modality: vision` task fell through to the generic baseline, and
`create_model` rejected vision names. This closed the largest promised-but-missing
modality gap.

## What changed

- `harness/models.py`: added `TimmVisionModel` (built-in image-classification
  backbone via timm/PyTorch) plus a lazy `_VisionClassificationDataset`. Torch and
  timm are imported inside methods (guarded by new `HAS_TORCH`/`HAS_TIMM` flags) so
  `import harness.models` stays fast on the status hot path. Registered the model in
  `available_model_names()` and `create_model()` under the names
  `vision` / `timm` / `cnn` / `image_classifier`.
- `pyproject.toml`: added an optional `vision` extra
  (`torch>=2.0`, `timm>=1.0`, `pillow>=10`) so the core install stays light.
- `harness/bridge/actions/experiments.py`: `create_experiment` now emits a vision
  model payload (`name: vision`, `backbone: convnext_tiny`, epochs/batch defaults)
  when the task modality is `vision`, instead of falling back to `baseline`.
- `tests/unit/test_vision_model.py`: new unit tests (registry dispatch, unsupported
  name, non-image variant, regression/multilabel subtask, missing image file, an
  end-to-end fit/predict on synthetic images with a small `pretrained=False`
  backbone on CPU, and a real-`UniversalTaskSpec` integration test).
- `tests/unit/test_bridge_module_boundaries.py`: converted the split-preservation
  test from byte-identity-against-a-historical-baseline to a structural-integrity
  test (coverage, dispatch identity, HUD/param re-export, public imports, fresh
  imports, exception boundary). See "Impact" for why.

## Approach

The model fits the existing per-row `fit(df, variant)` / `predict(df, variant)`
contract. For an `image` input variant it resolves file paths through the task
spec's existing `InputVariantSpec.resolve_media_paths` (which already handles
`media_dir`, candidate directories, and `/kaggle/input`), lazily loads RGB images
with PIL, and trains one timm classification head per subtask (AdamW +
CrossEntropyLoss, configurable epochs/batch/lr/weight-decay/augmentation).
Predictions return `{key, proba_key, classes_key}` exactly like the GBDT models, so
runner recording, validation, and normalization are unchanged.

Scope is deliberately **image classification**: segmentation/detection need
mask/box outputs that do not fit the per-row contract and are left to task plugins
or a future change. Regression and multilabel subtasks raise a clear error
directing users to a plugin (matching the GBDT models' multilabel guard). Device
auto-detects CUDA with a `device` override; tests pin `cpu`.

The boundary-test change was necessary, not incidental: the previous test pinned
every handler body byte-for-byte to the pre-split baseline `b530113`. That was a
valid one-time proof of the split, but it cannot survive legitimate handler edits
(advancing the constant is impossible because the post-split `bridge_actions.py` is
a facade with no handler bodies). The durable contract — coverage, dispatch,
re-exports, imports, exception boundary — is preserved.

## Evidence

- `tests/unit/test_vision_model.py`: 8 passed (end-to-end fit/predict on synthetic
  images, `resnet18`, `pretrained=False`, CPU, 1 epoch; plus a real-`UniversalTaskSpec`
  integration test and a multilabel-guard test).
- `tests/unit/test_models.py` + `tests/unit/test_vision_model.py`: 22 passed.
- `tests/integration/test_agent_bridge.py` + boundary + vision tests: 80 passed.
- Smoke tier: 84 passed.
- Full suite: 1345 tests passed, 2 skipped (`python tools/run_tests.py`, 1010.3 seconds).
- `ruff check` clean on all changed files; `git diff --check` clean.
- `create_model(spec, "vision", ...)` returns a `TimmVisionModel`; vision names
  appear in `available_model_names()`.

## Pre-merge self-review

Audited before merge (2026-12-12):

- **Fixed**: multilabel vision subtasks previously fell through to CrossEntropyLoss;
  they now raise like the GBDT models (regression / ranking / multilabel are
  rejected, directing users to a task plugin).
- **Verified**: the production path works against a real `UniversalTaskSpec`
  (`from_dict` image variant -> `resolve_media_paths` -> `fit`/`predict`), not just
  the mock-spec unit tests; this is now covered by an integration test.
- **Confirmed OK**: the grounding block is modality-independent (vision keeps the
  `verified_via: not_verified` default and the GroundingGate circuit breaker);
  `num_parameters()` returns a logical total the `ExperimentValidator` accepts;
  model governance treats the built-in vision model like the other built-ins
  (status `unverified`, allowed unless the task requires declared assets).
- **Known limitation**: `pretrained=True` (the default) downloads backbone weights
  at fit time — a network operation that bypasses the content-addressed model
  store. Tests use `pretrained=False`. Wiring vision backbones into model-asset
  provenance/pinning is tracked as a follow-up.

## Impact & follow-ups

- Vision tasks can now train a real backbone through the standard runner instead of
  silently using the generic baseline. Competition-level vision performance is still
  **unverified** (consistent with the roadmap's WIP status).
- Users install with `pip install '.[vision]'`; pretrained backbones download weights
  on first use (tests avoid this with `pretrained=False`).
- Follow-ups (separate PRs): segmentation/detection output contract, audio backbone,
  and wiring vision backbones into the model-asset provenance/pinning policy.