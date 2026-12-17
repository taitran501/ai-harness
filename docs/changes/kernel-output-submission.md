# Governed submission of a kernel version's output

- **Date**: 2026-12-17
- **PR**: [#163](https://github.com/taitran501/ai-harness/pull/163)
- **Branch**: `feat/kernel-output-submission`
- **Status**: open
- **Commits**: pending

## Why

A blind-agent audit against a mock Kaggle code competition showed that the
harness carried an agent from onboarding through a verified baseline but left no
governed way to submit. `SubmissionGate.evaluate` refused every kernel
submission with `UNVERIFIED_KERNEL_OUTPUT`, while the CLI
(`ai-harness submission dispatch ... --kernel --kernel-version`), the generated
skill and `docs/kaggle_execution.md` all advertised that path. In a real session
the agent then submitted through the raw Kaggle API, which is exactly the
behaviour the authority boundary (AGENTS.md rule 12) forbids. Refusals also left
no trace, so after a restart the next agent did not know why the last attempt
failed.

## What changed

- `harness/kernel_output_binding.py` (new): `bind_kernel_output` validates
  `owner/slug` and a positive version number, checks the version is `COMPLETE`,
  downloads only the named output file, stores it content-addressed under
  `.ai-harness/kernel_outputs/<owner>__<slug>/v<N>/<sha256>/` and writes a
  binding record. Each failure is a typed `SubmissionGateError`.
- `harness/submission_gate.py`: `evaluate` and `authorize_dispatch` accept a
  `kernel_client`. A kernel dispatch is bound first, then judged by the existing
  payload checks against the sealed run, so the kernel output must equal the
  plugin-built submission byte for byte. The receipt payload records
  `kind="kernel_output"`, the kernel, version and `output_binding` digest; the
  dispatch intent stores `kernel_output_name` and the binding.
  `record_gate_rejection` / `read_gate_rejections` keep an append-only
  `.ai-harness/submission_gate_rejections.jsonl`; every refused
  `authorize_dispatch` is recorded.
- `harness/kaggle_compat.py`: `kernel_session_status` and
  `download_kernel_output` address `owner/slug/version` and refuse an SDK that
  cannot address versions. `submit_submission` sends the bound output name to
  `competition_submit_code`.
- `harness/endgame_submission.py`: the tracker passes its client to the gate for
  kernel dispatches.
- `harness/agent_bridge.py`, `harness/bridge_hud.py`: the context packet carries
  `recent_gate_rejections` (unresolved refusals, newest last) and the HUD shows
  them with an instruction to resolve the cause through the harness.
- `docs/kaggle_execution.md`: code-competition dispatch semantics and refusal
  codes.

## Approach

The gate fetches the output itself instead of trusting a local file the agent
claims came from the kernel. The binding is anchored on an immutable kernel
version, and the receipt and permit bind that version, so a later version cannot
be swapped in between approval and dispatch. Reusing `_resolve_payload` keeps a
single evidence rule for both competition types: the dispatched bytes must be
reproducible from a sealed full run. A tolerance-based comparison for
non-deterministic GPU inference was considered and rejected for now because it
would need a per-task numeric contract; a mismatch is reported as
`PAYLOAD_EVIDENCE_MISMATCH` so the agent can seal the kernel's own predictions
as the run evidence instead.

A refusal counts as resolved once a later dispatch of the same competition was
authorized (a `prepared`, `submitted` or `reconciled` event), which keeps old
failures from crowding the HUD.

## Evidence

- New gate tests in `tests/integration/test_submission_manager.py`: successful
  binding (receipt validated against the v2 schema, stored copy, intent fields,
  permit rejects another version), refusals for a running version, missing
  output, different bytes and an unsafe output name (all logged, nothing
  reserved), an end-to-end tracker dispatch where `competition_submit_code`
  receives `submission.csv` for version 3, and an SDK without version
  addressing.
- `tests/unit/test_context_rendering_budget.py`: rejections reach the packet and
  HUD, malformed log lines are skipped, and a later authorized dispatch clears
  them.
- Full suite and ruff results are recorded in the PR.

## Impact & follow-ups

- Code competitions now have a governed submit path; the old blanket refusal is
  gone.
- Kernels whose inference is not bit-reproducible will be refused until their
  own predictions are sealed as the run evidence. A numeric-tolerance contract
  is a possible follow-up.
- `prepare_submission` in the agent bridge still stages local files only; kernel
  dispatch goes through `ai-harness submission dispatch`.
