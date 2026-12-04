# Hugging Face authentication for Colab workers

- **Date** 2026-12-04
- **Branch** `feat/colab-hf-token`
- **Status** Local worktree

## Why

Colab workers need Hugging Face authentication to download gated models such as Tiny Aya Global.

## Configuration

Set this opt-in in the task contract:

```yaml
task:
  runtime:
    enable_internet: true
    colab:
      forward_hf_token: true
```

Export a scoped read token as `HF_TOKEN` in the dispatcher environment. This path requires the Colab CLI, OpenSSH with a usable key, and a Colab account that supports SSH. Dry-runs can stage the bundle without a token.

Use `task.runtime.colab.bundle_files` to list workspace-relative Python modules outside the standard source directories that the worker needs.

## Transport and verification

AI-Harness provisions and uploads to its per-job Colab session, then sends the token through SSH standard input. The worker exposes it to the experiment process after dependency installation. The launcher redacts the literal token in streamed output and the exporter rejects results containing it. Use this option with trusted task code.

The Colab runner tests cover default dispatch, opt-in and missing-token handling, the SSH stdin payload, cleanup on SSH failure, and rejection of artifacts containing the credential across a read boundary. Live Colab SSH verification is pending.
