# Change: Kaggle Push Error Detection in Cloud Runner

## Why
Kaggle CLI can exit with code 0 even when `kaggle kernels push` fails with an error message on stdout (e.g. `Kernel push error: Maximum batch GPU session count of 2 reached.`). Cloud runner previously only inspected `p.returncode != 0`, causing it to proceed to polling a non-existent or stale kernel and eventually failing with a 404.

## What
In `harness/cloud_runner.py`, `_do_push` now prints the command output and raises `RuntimeError` if returncode != 0 or if "error" or "exception" is present in stdout/stderr.

## Evidence
Tested via framework smoke test suite (84 tests passed in 22.5s) and `ruff check`.
