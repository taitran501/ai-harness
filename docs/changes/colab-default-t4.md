# Default Colab jobs to T4

- **Date** 2026-12-16
- **PR** Pending
- **Branch** `feat/colab-default-t4`
- **Status** Open
- **Commits** Pending

## Why

Two requests for L4 failed during provisioning with Service Unavailable.
A subsequent explicit T4 request on the same Iris training data completed.
This is a practical default for the observed workload. Capacity varies.

## What changed

The Colab runner and job manager share one T4 default. The bridge delegates
omitted Colab hardware to the manager. CLI help, the generated agent skill
and the workflow guide describe the new behavior.

## Approach

Only resolve missing accelerator choices. Preserve explicit CPU, T4, L4,
G4, H100 and A100 requests. No provider retry or automatic accelerator
substitution is introduced. Other backend defaults remain unchanged.

## Evidence

The explicit T4 trial used a PyTorch network with 16 hidden units. All
three folds reported Tesla T4 with loss and gradients on cuda:0.
The sealed run covered 120 unique Iris IDs, scored 0.950204 macro-F1,
passed validation audit and terminated the session.

After the change a fresh experiment ID on the same workspace returned
`DRY_RUN` with `gpu=T4` when no GPU flag was supplied. The 13 Colab
tests passed, including worker command checks for omitted GPU, L4 and CPU.

## Impact and follow-ups

Pass `--gpu L4` to reproduce the previous selection. Explicit T4 ran live.
The new implicit default was checked through staging without allocating
another GPU. Existing generated skills need a refresh to show the new help.
