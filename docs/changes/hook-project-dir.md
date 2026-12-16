# Resolve the Claude Code guard hook from the project root

- **Date**: 2026-12-17
- **PR**: [#162](https://github.com/taitran501/ai-harness/pull/162)
- **Branch**: `fix/hook-project-dir`
- **Status**: open
- **Commits**: See branch history

## Why

The managed Claude Code hook was `python .ai-harness/hooks/block_manual_kaggle.py`. Claude Code runs command hooks in the session's current directory, so after any `cd` out of the workspace root (into `scratch/`, a worktree or a sibling repo) the script could not be found. Python exits with code 2 when it cannot open a script, and Claude Code treats exit code 2 as "block". Every later shell command was refused. This broke the module's own fail-open invariant, and it happened repeatedly in agent sessions on the ARC-AGI-3 workspace and in this framework repo.

Each `attach`/`sync` also left behind an empty `{"matcher": "Bash", "hooks": []}` group. The refresh removed our entry from inside its group, kept the group, and then appended a new group. The framework's own `.claude/settings.json` had collected three of them.

## What changed

- `harness/host_hooks.py`: the Claude entry now uses exec form: `"command": "python"` with `"args": ["${CLAUDE_PROJECT_DIR}/.ai-harness/hooks/block_manual_kaggle.py"]`. The Cursor entry keeps the relative command, because Cursor runs project hooks from the project root.
- `_replace_managed_entry` drops a group when removing the managed entry empties it. It also removes leftover groups that exactly match the old empty shape. User groups, including other `Bash` groups that have hooks, are kept.
- `tests/integration/test_framework_adoption.py`: asserts the exec-form entry, checks that a refresh leaves one group, checks that legacy shells are cleaned up while a user group survives, and runs the hook from a nested subdirectory with the root substituted. That last test confirms the hook still blocks `kaggle kernels push` and still allows other commands.

## Approach

The Claude Code hooks reference says exec form (`args` present) spawns without a shell and that Claude Code substitutes path placeholders such as `${CLAUDE_PROJECT_DIR}` into each argument. That works the same under Git Bash and PowerShell. Two alternatives were rejected:
- Shell form `"${CLAUDE_PROJECT_DIR}"/...` relies on shell expansion, which differs in PowerShell.
- An absolute path written at attach time breaks when the workspace moves or `.claude/settings.json` is shared across machines. It would then fail closed again.

A Claude Code version without exec-form support would run `python` with the hook JSON on stdin. That exits nonzero but not 2, which is a non-blocking error, so the failure stays open rather than closed.

## Evidence

`tests.integration.test_framework_adoption` and `tests.e2e.test_sync_e2e`: 104 tests passed on Windows. Ruff passed. The sessions that hit the bug got `can't open file '<cwd>\.ai-harness\hooks\block_manual_kaggle.py'` on every Bash call after changing directory.

## Impact & follow-ups

Existing workspaces pick up the new entry and lose the empty groups on the next `ai-harness attach` or `ai-harness sync`. The gate is unchanged: the hook blocks the same commands. Follow-up, not in this change: `SubmissionGate.evaluate` still rejects every kernel-bound submission (`UNVERIFIED_KERNEL_OUTPUT`), so code competitions have no governed submission path.
