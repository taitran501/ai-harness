# Change: Fix Kaggle Preflight Auth Probe Page Size Argument

## Why
`KaggleKernelManager._warn_if_cli_unauthenticated()` executed `kaggle kernels list --mine -v 1` to probe for CLI credentials. In Kaggle CLI 2.x, `-v` represents `--version` (which takes zero arguments), causing the command to fail with `kaggle: error: unrecognized arguments: 1`. Because the error output included the CLI usage string listing the subcommand `auth`, the error-keyword heuristic (`"auth" in blob`) triggered a false-positive warning: `WARNING: Kaggle CLI reports no usable authentication`.

## What
Updated the probe invocation to use `--page-size 1` instead of `-v 1`:
`["kaggle", "kernels", "list", "--mine", "--page-size", "1"]`.

## Evidence
- Executed probe returns code 0 with single result when authenticated.
- Eliminated false-positive unauthenticated warnings during dry-run and live dispatch.
- Smoke test suite continues to pass.
