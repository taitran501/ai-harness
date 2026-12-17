# Keep Kaggle jobs attached when polling loses auth, and reattach failed ones

- **Date**: 2026-12-17
- **PR**: [#165](https://github.com/taitran501/ai-harness/pull/165)
- **Branch**: `fix/kaggle-auth-reattach`
- **Status**: open
- **Commits**: Pending

## Why

In a real competition run (SemEval, 2026-11-18) the Kaggle OAuth token
expired while the harness worker was polling a long kernel. Every
`kaggle kernels status` call returned 403. Each 403 counted as a generic
`ERROR`. After ten in a row `wait_for_kernel` gave up and the worker raised, so
`main()` wrote `FAILED` and `_monitor_process` marked the job `FAILED`.

The kernel kept running on Kaggle. Because `_persist_job` refuses to move a
terminal job back to a non-terminal status, the harness had no way to pick it
up again. The agent then refreshed the token itself, wrote an ad-hoc
`scripts/watch_and_pull.py`, and pulled outputs straight into
`.ai-harness/artifacts/`. That bypassed the identity-checked import, which is
exactly what AGENTS rule 12 forbids.

The harness needed two things: losing polling must not be treated as the
kernel failing, and a job wrongly marked `FAILED` needs a safe, audited way to
reattach.

## What changed

- `harness/templates/kaggle_template.py`
  - `get_kernel_status` now classifies rejected credentials as `AUTH_ERROR`:
    401/403, unauthorized/forbidden, expired or invalid token, missing
    `kaggle.json`.
    - This comes from a new `KaggleKernelManager.is_auth_failure` and applies
      only to nonzero CLI exits and exceptions.
    - An unresolvable username for a bare slug returns `AUTH_ERROR` instead of
      raising.
  - `wait_for_kernel` returns after 3 consecutive `AUTH_ERROR`s. Transient
    `ERROR`s keep the existing budget of 10.
- `harness/job_state.py`
  - New `POLL_LOST_PROVIDER_STATUSES = {"AUTH_ERROR", "POLL_LOST"}`.
  - New `polling_lost_message(...)`. It tells the operator the kernel is still
    running, to re-authenticate, to call `wait_cloud_job` again, and never to
    pull outputs by hand.
- `harness/cloud_runner.py`
  - When `wait_for_kernel` ends without a terminal status, the worker records
    `status=RUNNING` with `provider_status=AUTH_ERROR|POLL_LOST`, the kernel
    slug and the guidance.
  - It then raises `RemotePollingLost`.
  - `main()` exits with code 3 without overwriting that state with `FAILED`.
- `harness/cloud_job_runner.py`
  - `_monitor_process` keeps a poll-lost Kaggle job `RUNNING` after the worker
    exits nonzero.
  - `_recover_kaggle_job`:
    - keeps the job `RUNNING` on `AUTH_ERROR`/`ERROR`/`UNKNOWN`, with guidance
      for `AUTH_ERROR`;
    - clears stale guidance once Kaggle answers `QUEUED`/`RUNNING`;
    - mirrors the probe into the worker state;
    - rate-limits probes to one per 15 s per job.
  - New `reattach_job(job_id)`:
    - Only an unverified `FAILED` Kaggle job with a recorded kernel slug
      qualifies.
    - It probes Kaggle first and reopens the job only on `QUEUED`, `RUNNING`
      or `COMPLETED`.
    - It records the prior failure in a new `CloudJob.reattach_history` and
      reopens the ledger reservation.
    - It then hands off to the normal recovery path.
    - Refusals carry a code: `PROVIDER_TERMINAL`, `PROVIDER_AUTH_ERROR`,
      `PROVIDER_ERROR`, `NOT_REATTACHABLE`, `REATTACH_UNSUPPORTED`,
      `ALREADY_ATTACHED`, `JOB_NOT_FOUND`.
  - `_persist_job(..., allow_reopen=True)` is the only path that may move a
    terminal job back to `RUNNING`.
- `harness/resource_ledger.py`: new `reopen(path, job_id)` returns that job's
  `FAILED` reservations to `RESERVED`, so the final wall time and GPU hours
  are recorded exactly once on the real terminal status.
- `harness/bridge/actions/cloud.py` and `harness/bridge_common.py`
  - `wait_cloud_job` and `inspect_cloud_job` accept `reattach`.
  - A refused reattach returns `FAILED` with the code.
  - A poll-lost job returns `FAILED`, with provider status and guidance, rather
    than looping until timeout or reporting success.
  - A `FAILED` Kaggle job that qualifies for reattach gets a `--reattach` hint.
  - The bare-kernel-slug fallback (`--job-id owner/slug`) treats `AUTH_ERROR`
    as `FAILED` with re-auth guidance. Before this, only `ERROR` was in its
    failure set, so the new status would have been reported as `SUCCESS`.
- `harness/skill_injector.py` and `docs/kaggle_execution.md`: operator
  guidance for auth expiry and `--reattach`.

## Approach

The existing `_recover_kaggle_job` path already re-probes Kaggle after a lost
worker and imports outputs through `pull_kernel_output` with full identity
verification. The fix keeps jobs on that path instead of adding a new import
route.

Reattach is a parameter on the existing `wait_cloud_job`/`inspect_cloud_job`
actions, not a new action (AGENTS rule 15: minimal change).

Reopening a terminal job is deliberately narrow:

- the provider must confirm the kernel is alive or complete;
- a verified result is never reopened;
- a provider-confirmed failure is never reopened;
- every reopen is recorded in `reattach_history` with the previous error.

Rejected alternatives:

- **Auto-reopen inside `_refresh_saved_job`.** It would silently change
  history on every `get_job`. An explicit operator request is safer.
- **Making every auth failure fatal.** That is the original bug.
- **Refreshing the OAuth token from the harness.** Login stays a deliberate
  user step (see `docs/kaggle_execution.md`).

## Evidence

- New `tests/unit/test_kaggle_poll_recovery.py`, 16 tests, all with Kaggle
  mocked:
  - auth vs transient classification;
  - an auth word inside a successful response does not change status;
  - username failure;
  - early stop after 3 auth errors, and recovery after an auth blip;
  - worker exit code 3 keeps the job `RUNNING`;
  - the full AUTH_ERROR → RUNNING → COMPLETED recovery with the identity
    passed to `pull_kernel_output`;
  - probe rate limiting;
  - every reattach refusal code;
  - a successful reattach with history, ledger reopen, and no re-fail from the
    stale worker record;
  - ledger terminal → reopen → terminal accounting.
- `tests/integration/test_agent_bridge.py::TestWaitCloudJobReattach`, 3 tests:
  - the hint appears without a probe;
  - a provider-confirmed failure is refused;
  - a reattach followed by lost auth reports `FAILED` with guidance.
- `tests/e2e/test_kaggle_runtime.py`: the CLI-failure case now expects `AUTH_ERROR`
  for 403 and `ERROR` for a connection reset. A failed call is still never
  `COMPLETED`.
- Full suite: 1452 tests. The only failure was that pre-existing 403 assertion,
  since updated; the Kaggle modules rerun 44/44 OK. `ruff check harness/ tools/ tests/`
  is clean.

## Impact & follow-ups

- Workers from before this change still write `FAILED` on auth loss. Their
  jobs can now be recovered with `wait_cloud_job --reattach`.
- Modal and Colab jobs do not get reattach; it is Kaggle-only because only
  Kaggle has the provider-side recovery path.
- The harness does not re-authenticate on its own; the operator runs
  `kaggle auth login`.
