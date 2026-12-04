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

Export a scoped read token as `HF_TOKEN` in the dispatcher environment. Install `ai-harness[colab]` for the dispatcher dependency and install the Colab CLI separately. The bootstrap installs `cryptography` in the worker when needed. Dry-runs can stage the bundle without a token.

Use `task.runtime.colab.bundle_files` to list workspace-relative Python modules outside the standard source directories that the worker needs.

## Transport and verification

AI-Harness provisions and uploads to its per-job Colab session. The worker generates an ephemeral RSA key and exposes its public half through Colab. The dispatcher uses RSA-OAEP and AES-GCM to seal the token before launching via `colab exec`. The worker consumes the private key once and exposes the plaintext to the experiment process after dependency installation. The launcher redacts the literal token in streamed output and the exporter rejects results containing it. Use this option with trusted task code.

The Colab runner tests cover default dispatch, opt-in and missing-token handling, encrypted execution, long OAuth credentials, cleanup on execution failure, and rejection of artifacts containing the credential across a read boundary. The execution path was selected after Colab refused SSH with HTTP 403 on a newly provisioned L4.
