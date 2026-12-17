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
    `pyproject.toml`, install with `pip install -e ".[test]"`.
  - A global git identity and `init.defaultBranch main`, because several
    tests create throwaway repositories and commit to them.
  - Superseded PR runs are cancelled; runs on `main` are never cancelled.
  - `permissions: contents: read`; no secrets.
- `AGENTS.md` §4: a CI paragraph (what runs where; CI does not replace the
  local pre-push run; tests stay credential-free and offline).

## Approach

- **Both tiers, both OSes.** The fast tier gives feedback in a few minutes;
  the full tier is the real merge gate. The repo is public, so Actions minutes
  are free, and the user develops on Windows, so Windows path and encoding
  behaviour must be covered as well as Linux.
- **Minimal dependencies.** Only the core dependencies plus the `test` extra
  are installed. The `cloud` extra (`modal`, `kaggle`) is left out: the suite
  already mocks those SDKs or tolerates their absence, and installing them
  would only add ways for a test to reach a real provider.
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

<!-- filled in from the PR's CI run -->

## Impact & follow-ups

- Every PR now shows lint, fast-tier and full-tier checks on Linux and
  Windows.
- Follow-up for the repo owner: mark the checks as required in the `main`
  branch protection rules so a red PR cannot be merged.
