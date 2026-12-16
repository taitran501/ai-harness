"""Read-only workspace discovery, before a task or an agent session exists."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

from harness.project import MANIFEST_RELATIVE_PATH


def is_framework(root: Path) -> bool:
    return all((root / name).is_file() for name in (
        "harness/project.py", "tools/bootstrap_task.py", "pyproject.toml",
    ))


def workspace_path(root: Path, name: str | Path) -> Path:
    """Resolve relative and absolute inputs without following redirected workspace paths."""
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Use a path inside the workspace without redirects: {name}")
    return path


def _external_result(root, path):
    stat = path.stat()
    entry = {"source": path.relative_to(root).as_posix(), "evidence_status": "unverified",
             "modified_ns": stat.st_mtime_ns, "bytes": stat.st_size}
    if stat.st_size > 256 * 1024:
        return dict(entry, issue="too_large")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError, RecursionError):
        return dict(entry, issue="unreadable_json")
    if not isinstance(data, dict):
        return dict(entry, issue="expected_object")
    # Show only scalar numbers, never raw examples, predictions or arbitrary text.
    metrics = data.get("metrics", data)
    if isinstance(metrics, dict):
        pairs = [
            (key, value) for key, value in metrics.items()
            if len(key) <= 80 and type(value) in (int, float)
            and abs(value) < 1e308 and math.isfinite(value)
        ]
        entry["metrics"] = dict(pairs[:32])
        if len(pairs) > 32:
            entry["truncated"] = True
    return entry


def discover_workspace(project_root, *, mode="auto", metrics_dir=None):
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Workspace directory does not exist: {root}")
    report = {"root": str(root), "read_only": True, "mode": mode}
    if metrics_dir is not None:
        metrics_dir = str(metrics_dir)
    if is_framework(root):
        return dict(report, workspace="framework", next_action="Select the competition directory with --project-root.")
    attached = (root / MANIFEST_RELATIVE_PATH).is_file()
    files = ("configs/task.yaml", "docs/TASK.md", "splits/fold_assignments.tsv", "AGENTS.md",
             "dataset", "data", "notebooks", "submission.csv")
    assets = [name for name in files if (root / name).exists()]
    scripts = sorted({p.relative_to(root).as_posix() for folder in (root, root / "src", root / "scripts")
                      if folder.resolve() == folder for p in folder.glob("*.py")
                      if p.is_file() and p.resolve() == p and p.name != "__init__.py"})
    report.update(workspace="attached" if attached else ("existing" if scripts or assets else "empty"),
                  assets=assets, scripts=scripts, attached=attached)
    if mode in {"auto", "observe", "integrate"}:
        folders = ("outputs", "results", "runs") if metrics_dir is None else (metrics_dir,)
        results = []
        report["external_scope"] = {"directories": list(folders), "pattern": "metrics.json at depth 0–2",
                                    "max_files": 100, "refresh": "snapshot"}
        for folder in folders:
            directory = workspace_path(root, folder)
            if directory == root / ".ai-harness" or (root / ".ai-harness") in directory.parents:
                raise ValueError("Use ai-harness status for managed artifacts.")
            if metrics_dir is not None and not directory.is_dir():
                raise ValueError(f"Metrics directory missing: {directory}")
            for pattern in ("metrics.json", "*/metrics.json", "*/*/metrics.json"):
                for path in directory.glob(pattern):
                    if len(results) >= 100:
                        report["external_scope"]["truncated"] = True
                        break
                    if path.resolve() != path or not path.is_file() or root / ".ai-harness" in path.parents:
                        continue
                    try:
                        results.append(_external_result(root, path))
                    except OSError:
                        continue  # A producer may rotate the file between reads.
        report["external_results"] = sorted(results, key=lambda item: item["source"])
    if mode == "observe":
        report["next_action"] = "Repeat to refresh. External metrics are unverified and never enter the candidate pool."
    elif mode == "integrate":
        report["adapter"] = {
            "config_fragment": {"experiment": {"approach": "custom_script"},
                                "execution": {"mode": "script", "entrypoint": "<reviewed relative .py path>"}},
            "arguments": ["--exp-dir", "--config"],
            "validation": "Read harness.script_validation.load_validation_manifest()['partitions']. "
                          "Train on train_ids only and emit one OOF row for each ID in validation_ids.",
            "output": "oof_predictions.csv inside --exp-dir with sample IDs and task predictions",
            "multiple_stages": "Use execution.mode=pipeline and execution.entrypoints in execution order.",
        }
        if len(scripts) == 1:
            report["adapter"]["config_fragment"]["execution"]["entrypoint"] = scripts[0]
        report["next_action"] = ("Review the existing splits and script interface before adapting. "
                                 "Validate and attach the task with --local-only if needed. Run a Bridge smoke test first.")
    elif attached:
        report["next_action"] = "Run ai-harness-agent context in this workspace. Preserve the current task and splits."
    elif "configs/task.yaml" in assets:
        report["next_action"] = ("Review ai-harness validate-task --config configs/task.yaml then "
                                 "ai-harness attach --local-only to keep host settings unchanged.")
    elif scripts or "splits/fold_assignments.tsv" in assets:
        report["next_action"] = "Inspect existing work with ai-harness onboard --mode integrate or --mode observe."
    else:
        report["next_action"] = "Review the rules and run ai-harness onboard --mode bootstrap with an extracted dataset and docs/TASK.md."
    return report


def stage_attachment(root, stage, config, *, required=(), plugin=None, preview=False):
    """Generate outside the workspace. Publish exclusively with the manifest last."""
    from harness.project import attach_project

    result = attach_project(stage, config, plugin_id=plugin, install_global=False, install_hooks=False)
    files = sorted(path.relative_to(stage) for path in stage.rglob("*") if path.is_file())
    files.remove(MANIFEST_RELATIVE_PATH)
    files.append(MANIFEST_RELATIVE_PATH)
    preserved = [rel for rel in files if workspace_path(root, rel).exists()]
    conflicts = [rel for rel in preserved if rel in required or rel == MANIFEST_RELATIVE_PATH]
    if conflicts:
        raise FileExistsError(f"Preserving existing files: {conflicts}. Run ai-harness onboard first.")
    files = [rel for rel in files if rel not in preserved]
    if not preview:
        created = []
        try:
            for rel in files:
                path = workspace_path(root, rel)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    created.append(path)
                    with (stage / rel).open("rb") as source:
                        shutil.copyfileobj(source, output)
        except BaseException:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise
    return {
        "task_id": result["task_id"], "plugin_id": result["plugin_id"],
        "files_to_create" if preview else "created": [rel.as_posix() for rel in files],
        "preserved": [rel.as_posix() for rel in preserved],
        "global_skills": "unchanged", "host_hooks": "unchanged",
    }


def attach_local(project_root, task_config, plugin):
    root = Path(project_root).expanduser().resolve()
    config = workspace_path(root, task_config).relative_to(root)
    if not (root / config).is_file():
        raise FileNotFoundError(config)
    if config == MANIFEST_RELATIVE_PATH or (root / MANIFEST_RELATIVE_PATH).exists():
        raise FileExistsError("An attachment already exists or the config path is reserved. Inspect with ai-harness onboard.")
    with tempfile.TemporaryDirectory(prefix="harness-attach-") as tmp:
        stage = Path(tmp).resolve()
        (stage / config).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / config, stage / config)
        report = stage_attachment(root, stage, config, plugin=plugin)
    return dict(report, status="ATTACHED", task_config=config.as_posix(),
                next_action="Review ai-harness-agent context before running experiments.")
