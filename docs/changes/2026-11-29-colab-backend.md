# Add Google Colab execution

- **Date** 2026-11-29
- **Branch** Working tree
- **Status** Open

## Why

Workspaces with Google Colab access need a GPU execution backend that uses the task's existing validation contract, consent and artifact checks.

## What changed

- Set task.execution.backend to colab to route full validation through the Google Colab CLI. The default accelerator is L4. Pass --gpu CPU to select CPU or pass an accelerator supported by the CLI.
- The dispatcher stages the active config, code and consented data in a private, per-run session. It executes the bundled runner, downloads sealed output, closes the session and validates artifact identity and hashes before publication.
- Explicit CLI probes use a single fold and a sample bound. Their artifacts remain under probes/. Agent Bridge smoke tests continue to default to local execution.

## Approach

Use the [official Colab CLI](https://github.com/googlecolab/google-colab-cli) for session lifecycle and transfer. Reuse the cloud preflight, task-scoped upload consent, dependency resolver, validation runner and atomic artifact publisher.

~~~powershell
colab sessions
ai-harness cloud preflight --provider colab --config configs/exp001.yaml
ai-harness cloud consent --provider colab --confirm-upload
ai-harness set-backend colab --lock
ai-harness-run --config configs/exp001.yaml --backend colab --gpu L4 --debug --fold 0
~~~

Record consent only for data authorized for transfer to Colab. The Agent Bridge action run_full_validation can dispatch complete validation once the workspace gates allow it.

## Evidence

- Google Colab CLI 0.8.0 ran a two-fold synthetic full CV on an L4. The task executed CUDA operations, returned all 32 expected OOF IDs and produced a verified immutable artifact. The dispatcher closed the session.
- The StereoQueerEval MiniLM configuration completed a bounded one-epoch probe on a Colab T4 and locally with synthetic TSVs. Colab returned all 18 expected fold-0 predictions and closed the session. A separate L4 allocation for that probe returned HTTP 503 before the upload, so the probe used T4. The earlier two-fold L4 transport test completed successfully.
- The targeted framework regression suite passed 108 tests and the smoke tier passed 84. The Colab transport tests cover selection bounds, data fingerprint drift, archive path validation and cleanup after a failed transfer.
- StereoQueerEval passed 14 local unit tests and static task validation. Its adapter loaded 7,627 rows and resolved all five folds. A local scorer check accepted the conditional fallback value that had failed during the earlier Kaggle run.

- The real StereoQueerEval MiniLM probe completed on an NVIDIA L4 after upload consent. Run job_colab_371feb1c424544ae8d4905d74a6fc33d sealed all 96 expected fold-0 validation IDs and terminated its session. It trained on 96 sampled rows. All 96 validation rows were English.
- The probe exposed a scoring inconsistency. The saved OOF score was 0.266619 with the raw target-type alias. Removing that alias reproduced the fold score of 0.242586. The alias and routed predictions differ on 30 of 50 gold hateful rows. Resolve the C-type scoring input before comparing full CV results.

## Impact & follow-ups

The managed local worker must remain active through download. The current backend requires internet access and a model configuration that needs no pre-mounted model assets. Use the Colab CLI to inspect or stop a session if the worker is interrupted.
