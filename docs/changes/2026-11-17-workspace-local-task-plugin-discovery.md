# Change: Workspace-Local TaskPlugin Discovery

## Why
Previously, non-default competition task adapters required registering entry points via `pyproject.toml` and performing a `pip install -e .` of the adapter package. In standalone workspaces and cloud/Kaggle execution environments, workspaces contain custom data loaders and metric handlers in `src/plugin.py` without being distributed Python packages. Without workspace discovery, the runner fell back to `DeclarativeTaskPlugin`, which lacks task-specific dataset transformation (such as decomposing complex multi-target columns).

## What
In `harness/plugins.py`, `load_task_plugin` now checks `context.project_root` for workspace-local `TaskPlugin` subclasses (in `src/plugin.py`, `plugin.py`, or `src/<plugin_id>.py`) before falling back or raising errors. If found and passing contract validation, the local adapter is loaded directly.

## Evidence
Tested via framework smoke suite (84 tests passed in 15.0s) and verified in StereoQueerEval workspace where `StereoQueerEvalPlugin` in `src/plugin.py` was cleanly discovered and loaded 7,627 samples with full multi-task target columns.
