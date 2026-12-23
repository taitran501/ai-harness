# Run the quality gates on GitHub Actions

- **Date**: 2026-12-18
- **PR**: [#166](https://github.com/taitran501/ai-harness/pull/166)
- **Branch**: `ci/github-actions`
- **Status**: open
- **Commits**: see PR

## Why

PRs #161–#165 merged with zero CI checks. The AGENTS.md §4 gates (ruff, the
fast tier, the full suite) ran only when someone remembered to run them
locally, and the full suite takes about 15 minutes, so it was easy to skip.
A regression could reach `main` without any automated signal.

## What changed

- `.github/workflows/ci.yml` (new), triggered on every pull request, on push
  to `main`, and on manual dispatch:
  - **Lint (ruff)** on `ubuntu-latest`: `ruff check harness/ tools/ tests/`
    with ruff pinned to 0.16.2 (the version the gate is maintained against),
    policy from `ruff.toml`.
  - **fast tier** (`python tools/run_tests.py --fast`) and **full tier**
    (`python tools/run_tests.py`) on `ubuntu-latest` and `windows-latest`.
    The four test jobs run in parallel; `fail-fast: false` so one OS failing
    does not hide the other.
  - Python 3.11, `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, pip cache keyed on
    `pyproject.toml`, install with `pip install -e ".[test,cloud]"`.
  - On Windows, `TEMP`/`TMP` point to `runner.temp` instead of the 8.3
    short path the runner sets by default.
  - A global git identity and `init.defaultBranch main`, because several
    tests create throwaway repositories and commit to them.
  - Superseded PR runs are cancelled; runs on `main` are never cancelled.
  - `permissions: contents: read`; no secrets.
- `tests/e2e/test_cloud_runners.py`: the two `get_full_status` cache tests
  stub the non-GPU probes instead of running real `modal`/`kaggle`/`docker`
  CLIs (see Approach).
- `AGENTS.md` §4: a CI paragraph (what runs where; CI does not replace the
  local pre-push run; tests stay credential-free and offline).

## Approach

- **Both tiers, both OSes.** The fast tier gives feedback in a few minutes;
  the full tier is the real merge gate. The repo is public, so Actions minutes
  are free, and the user develops on Windows, so Windows path and encoding
  behaviour must be covered as well as Linux.
- **Dependencies: `.[test,cloud]`.** The first CI run used only `.[test]`
  and 7 tests errored on both OSes (reproduced locally in a clean venv):
  `test_kaggle_cli` (`TestKaggleClientCompetitionDiscovery`,
  `TestCodabenchCompat`) and `test_hud_ergonomics` construct a real
  `KaggleClient` (needs `kagglesdk` or `kaggle`) and patch `requests.*`
  (needs `requests`). These tests have no skip guard, so the `cloud` extra is
  part of the test environment. With it installed and an empty
  `KAGGLE_CONFIG_DIR`, both modules pass locally (144 tests): the client is
  built without credentials and every call is mocked.
- **Windows temp path.** On the first run 16 more tests failed only on
  Windows. The runner's `TEMP` is the 8.3 short path
  `C:\Users\RUNNER~1\AppData\Local\Temp`. The harness resolves paths
  (`RUNNER~1` → `runneradmin`), so tests that compare against the
  unresolved temp path fail, and the workspace-boundary check rejects the
  short form ("Use a path inside the workspace without redirects"). The
  workflow sets `TEMP`/`TMP` to `runner.temp` (a long path) on Windows.
- **Hermetic env-probe cache tests.** On the second run the Windows full
  tier had 2 errors in `tests/e2e/test_cloud_runners.py`
  (`test_get_full_status_uses_cache_on_second_call`,
  `test_get_full_status_force_bypasses_cache`): tearDown could not delete
  the temp workspace (`WinError 32`, in use by another process). These
  tests check only GPU-probe caching but ran the other probes for real:
  `modal profile list`, `kaggle config view`, `docker info` and local LLM
  port pings. On a cold Windows runner a console-script launcher
  (`modal.exe`/`kaggle.exe`) can exceed its timeout. `subprocess.run` then
  kills only the launcher, and its Python child keeps the workspace as its
  cwd. The two tests now stub the four non-GPU `_probe_*` methods, as the
  neighbouring `test_environment_detector_full_status` already does. The
  GPU probe and the caching wrappers are still the real code under test;
  nothing is skipped.
- **No credentials.** A search of `tests/` found only fake values
  (`KAGGLE_USERNAME=""` with a temp `KAGGLE_CONFIG_DIR`, fixture log text).
  The only `urlopen` calls target dashboard/bridge servers the tests start on
  localhost. Nothing needs Kaggle, Modal or Codabench secrets.
- **`HARNESS_FRAMEWORK_DIR` unset.** GitHub runners do not set it, and
  `tools/run_tests.py` removes every `HARNESS_*` / `AI_HARNESS_*` variable
  before running anyway, so the workflow does not need to do anything.
- **Line endings.** Windows runners check out with `core.autocrlf=true`, the
  same as the user's machine, so the Windows job matches local behaviour.
- Rejected: running the full tier only on push to `main`. Then a PR could
  merge with only the fast tier green, which is how slow-module regressions
  slipped through before.

## Evidence

CI run on PR #166 (third push), all five jobs green:

| Job | Result |
|-----|--------|
| Lint (ruff) | All checks passed |
| fast tier (ubuntu-latest) | 1252 tests OK (4 skipped), 125 s |
| fast tier (windows-latest) | 1252 tests OK (4 skipped), 153 s |
| full tier (ubuntu-latest) | 1433 tests OK (4 skipped), 188 s |
| full tier (windows-latest) | 1433 tests OK (4 skipped), 275 s |

1433 is every test in the tree: `unittest` discovery via
`tools/run_tests.py` and `pytest --collect-only` both count 1433. Earlier
runs on this PR: run 1 (`.[test]` only) had 7 Kaggle/Codabench errors on
both OSes plus 16 Windows 8.3-path failures; run 2 (cloud extra + long
TEMP) failed only the 2 Windows `WinError 32` cache tests fixed above.
Locally, `tools/run_tests.py test_cloud_runners` passes (19 tests) and ruff
is clean.

## Impact & follow-ups

- Every PR now shows lint, fast-tier and full-tier checks on Linux and
  Windows. A full PR run takes about 6 minutes of wall time.
- Follow-up for the repo owner: mark the checks as required in the `main`
  branch protection rules so a red PR cannot be merged.
- Possible product issue (not fixed here): the harness rejects or
  mismatches workspaces under an 8.3 short path (`C:\Users\LONGNA~1\...`).
  This affects Windows users whose `TEMP` or workspace path uses short names.
  CI avoids it by using a long temp path.
- The Kaggle/Codabench client tests depend on the optional `cloud` extra
  with no skip guard; `pip install -e ".[test]"` alone is not enough to run
  the suite.
- `test_session_resilience.TestActiveSessionSelectionStable.test_get_active_or_create_prefers_active_flag`
  failed once in a local clean-venv fast run and passed in every CI job; it
  may be flaky.
