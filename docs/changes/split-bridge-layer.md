# Split the bridge layer by responsibility

- **Date**: 2026-12-12
- **PR**: [#141](https://github.com/taitran501/ai-harness/pull/141)
- **Branch**: `refactor/split-bridge-layer`
- **Status**: open
- **Commits**: `305e079`

## Why

The bridge had grown into two large implementation modules: `bridge_actions.py` contained 32 handlers across unrelated responsibilities, while `agent_bridge.py` mixed session/orchestration code with context rendering and model/HUD summaries. This made ownership and review boundaries unclear without changing the public bridge contract.

## What changed

- Added nine action-handler mixins under `harness/bridge/actions/`: model assets, research, workspace, data, experiments, cloud, candidates, submissions, and endgame.
- Moved the six HUD/rendering helpers into `harness/bridge_hud.py`, including compact context rendering, research continuity, reconciliation reports, model summaries, and adoption guidance.
- Moved parameter normalization into `harness/bridge/params.py`, keeping one implementation shared by guards and handlers.
- Retained `harness/bridge_actions.py` as a compatibility facade that aggregates the domain mixins and re-exports the normalization helpers.
- Kept `harness/agent_bridge.py` as the public bridge entry point and re-exported the moved helpers for existing imports.
- Added `tests/unit/test_bridge_module_boundaries.py` to check complete handler coverage, unchanged implementations, public imports, fresh imports, dispatch signatures, and exception handling. The preservation checks resolve their baseline from the pinned pre-split commit (`b530113`) rather than `HEAD`, because `HEAD` already contains the split; shallow clones without that ref skip the preservation checks instead of comparing against the wrong baseline.

## Approach

The split is structural rather than behavioral. Handler bodies were moved without rewriting their control flow, and the existing multiple-inheritance composition remains on the same `AgentBridge` instance. The compatibility facades preserve existing import paths and patch targets, including `harness.agent_bridge.AgentBridge`, `harness.bridge_actions.ActionHandlerMixin`, and the existing `harness.agent` shims.

The domain modules do not import one another for business logic. Shared input normalization is isolated in `params.py`; the HUD module contains formatting and read-only summaries, not action execution or approval logic. This avoids introducing a new dependency graph while making the next domain-specific change easier to locate.

## Evidence

- Focused regression selection: 257 tests passed across bridge, HUD, truthful-observation, audit-hardening, submission, model-resolution, and module-boundary tests.
- New module-boundary tests: 15 passed.
- Smoke tier: 84 tests passed.
- Ruff checks passed for the changed bridge modules and new boundary tests.
- `git diff --check` passed.
- AST comparison against the pre-change files confirmed 32 unchanged handler bodies, 37 unchanged `AgentBridge` methods, six unchanged HUD helpers, and two unchanged parameter helpers.
- Full suite: 1339 tests passed, 2 skipped (`python tools/run_tests.py`, 1010.3 seconds).
- Re-verified after rebasing onto main and the boundary-test baseline fix: full suite 1339 passed, 2 skipped (625.2 seconds).

## Impact & follow-ups

Existing imports and CLI behavior remain unchanged. The largest remaining bridge implementation file is still `agent_bridge.py`; session, context, and execution orchestration can be split in a later bounded change if needed. This PR does not change action schemas, approval tiers, persistence, or execution backends.
