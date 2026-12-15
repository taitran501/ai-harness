# Open ASR / text-generation task scope in the generic scoring path

- **Date**: 2026-12-12
- **PR**: — (working tree, branch `feat/asr-task-support`)
- **Branch**: `feat/asr-task-support`
- **Status**: open
- **Commits**: — (pending)

## Why

The harness already computed ASR metrics — `compute_wer`, `compute_cer`,
`compute_edit_distance`, `compute_bleu`, `compute_exact_match` — and
`evaluate()` had a dedicated branch for the `speech_recognition` /
`text_generation` task families. But those branches were unreachable through
the generic path:

1. `GENERIC_ALLOWED_METRICS` (the single source of truth the runner preflight
   and `task_validate` consult) did not list `speech_recognition` or
   `text_generation`, so an ASR task was rejected at preflight with
   "Unsupported task metric at preflight" / flagged "not a generic metric"
   before any compute.
2. `KNOWN_TASK_TYPES` in `task_validate.py` did not include the
   speech/generation family, so `ai-harness validate-task` reported
   "unknown task_type".

Net effect: users could not run ASR / transcription / translation tasks through
the harness without writing a custom `paths.metrics_evaluator`, even though the
scoring logic already existed. This change opens the scope so ASR and
text-generation tasks are first-class and compatible with the generic aggregate.

## What changed

- `harness/evaluation.py`:
  - Added `_GENERATION_METRICS = {wer, cer, bleu, exact_match}`.
  - Registered `speech_recognition` and `text_generation` in
    `GENERIC_ALLOWED_METRICS` (both map to `_GENERATION_METRICS`, matching the
    shared `evaluate()` branch).
  - Updated the table's docstring comment: ASR removed from the "not generically
    scorable" list; noted speech/text generation are scorable via
    `_GENERATION_METRICS`.
- `harness/task_validate.py`:
  - Added the speech/generation family to `KNOWN_TASK_TYPES`:
    `speech_recognition`, `asr`, `transcription`, `text_generation`,
    `generation`, `seq2seq`, `summarization`, `translation` (canonical forms +
    aliases so any recognized top-level `task_type` validates).
- `harness/artifacts.py`:
  - Registered the new generic scorer hash in `CANONICAL_GENERIC_SCORER_HASHES`.
    `scorer_sha256` seals the `harness.evaluation` source, so the additive
    evaluation change produced a new hash; registering it keeps completed runs
    valid (existing metric scoring is unchanged).
- `tests/unit/test_task_spec.py`:
  - `test_asr_and_generation_task_types_validate_clean`: ASR/generation task.yaml
    passes static validation with no "unknown task_type" error and no "not a
    generic metric" flag.
  - `test_allowed_table_matches_evaluate_for_speech_recognition`: every metric in
    `GENERIC_ALLOWED_METRICS["speech_recognition"]` is accepted by `evaluate()`;
    `text_generation` shares the same set; a non-generation metric (`accuracy`) is
    rejected.

## Approach

Purely additive scope/schema extension — no change to the scoring mechanics,
model factory, or data pipeline. `TASK_TYPE_NORMALIZATIONS` already collapses
`asr`/`transcription` → `speech_recognition` and
`generation`/`seq2seq`/`summarization`/`translation` → `text_generation`, and
`evaluate()` already routes both canonical forms through one branch computing
`{wer, cer, bleu, exact_match}`. So the only gap was the two allow-lists not
knowing about these task types. We registered them to match, keeping the table in
sync with `evaluate()` (the invariant the existing
`test_allowed_table_matches_evaluate_*` tests enforce). Aliases were added to
`KNOWN_TASK_TYPES` because the top-level `task_type` is not run through
`TASK_TYPE_NORMALIZATIONS`, so a top-level `task_type: asr` must validate directly.

Deliberately NOT done (out of scope): an ASR/transcription model in the model
factory, audio preprocessing, and opening `segmentation`/`detection`/`ner`
(which have the same allow-list gap but are separate task families).

## Evidence

- 2 new tests pass (`test_asr_and_generation_task_types_validate_clean`,
  `test_allowed_table_matches_evaluate_for_speech_recognition`).
- `tests/unit/test_task_spec.py` + `tests/unit/test_evaluation_contracts.py`:
  79 passed.
- Smoke tier: 84 tests OK.
- `tests/integration/test_audit_hardening.py`: 14 passed (scorer-hash
  compatibility re-registered after the evaluation change).
- `ruff check harness/evaluation.py harness/task_validate.py
  harness/artifacts.py tests/unit/test_task_spec.py`: All checks passed.
- Manual: `evaluate()` on a `speech_recognition` spec returns wer=0.25 / cer=0.13;
  a `text_generation` (translation) spec returns bleu=0.61; `KNOWN_TASK_TYPES`
  accepts all speech/generation forms.

## Impact & follow-ups

- ASR / transcription / translation / summarization tasks can now be declared in
  `configs/task.yaml` and scored by the generic aggregate (WER/CER minimized,
  BLEU/exact-match maximized) without a custom scorer.
- Known limitation: there is still no built-in ASR model in `harness/models.py`,
  so producing predictions for an ASR task requires a task plugin `build_model`
  hook or an external experiment script. A built-in transcription model (e.g.
  Whisper/wav2vec2) is a natural follow-up.
- `segmentation`, `object_detection`, and `token_classification`/`ner` still have
  the same allow-list gap and remain custom-scorer-only; opening them is a
  separate follow-up.
