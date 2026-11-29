# Verify Colab artifacts with workspace-local scorers

- **Date** 2026-11-29
- **PR** Local worktree
- **Branch** fix/colab-workspace-scorer
- **Status** Open
- **Commits** Recorded in Git

## Why

An attached workspace can resolve a task-local scorer while its manifest still declares the default plugin ID. Colab imported results through the shared publisher without passing that resolved scorer. The publisher's default-plugin path could compare the result against the declarative scorer identity.

## What changed

Colab discovers the attached task plugin on the receiving machine and passes it into the atomic artifact publisher. The run identity manifest and sealed files are still checked by the same publisher.

## Approach

Resolve the plugin from the workspace and active task spec when validating downloaded artifacts. This follows the runner and journal verification paths and also applies to bounded probes.

## Evidence

All six Colab runner tests passed. A regression test attaches a fixture with the default plugin ID and a workspace scorer, exercises the Colab import path with the provider mocked, and checks the publisher receives the workspace scorer.

## Impact & follow-ups

Existing sealed artifacts keep their original scorer identity. Workspace-specific evaluation changes must be tested against the current task's OOF contract before comparing new runs.
