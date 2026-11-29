"""`ai-harness status` — single-command attach health + workspace state.

Designed to be the first command an agent runs in a fresh conversation.
Returns JSON (default) or a short human-readable summary so the agent does
not have to re-discover install location, active project, session state,
artifact integrity, and cloud readiness via multiple probing tasks.

Failure mode: never raises. Every section is wrapped in its own try/except
so one bad section does not hide the rest (an agent diagnosing an install
conflict still needs the other sections).
"""

from __future__ import annotations

import importlib.metadata as _importlib_metadata
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HARNESS_PACKAGE_CANDIDATES = ("harness", "ai_harness", "ml_harness")


def _installed_info() -> Dict[str, Any]:
    """Locate the harness package actually in sys.path and its origin."""
    for name in HARNESS_PACKAGE_CANDIDATES:
        try:
            module = __import__(name, fromlist=["__path__"])
        except Exception as exc:  # pragma: no cover - defensive
            return {"package": name, "found": False, "error": str(exc)}
        path = getattr(module, "__file__", None)
        if not path:
            continue
        path = Path(path).resolve()
        top = path.parent.parent  # site-packages/harness/__init__.py -> site-packages
        in_site_packages = "site-packages" in str(top).replace("\\", "/")
        return {
            "package": name,
            "found": True,
            "file": str(path),
            "origin": "site-packages" if in_site_packages else "repo-editable-or-local",
            "version": _importlib_metadata.version("ai-harness")
            if _installed_dist("ai-harness")
            else None,
        }
    return {"found": False, "error": "no harness module importable"}


def _installed_dist(name: str) -> bool:
    try:
        return _importlib_metadata.version(name) is not None
    except Exception:
        return False


def _framework_section(project_root: Optional[str]) -> Dict[str, Any]:
    """Framework provenance (single-install architecture).

    Reports which framework root the workspace resolved to, whether it is the
    shared canonical checkout (single-install) or a legacy per-workspace
    clone, the recorded pointer, and an advisory when the import origin does
    not match the resolved root (the shared install is stale and needs a
    one-time ``pip install -e``).
    """
    from harness.project import MANIFEST_RELATIVE_PATH, read_framework_pointer
    from harness.toolchain import FRAMEWORK_DIR_ENV, current_origin, find_framework_root

    root = Path(project_root or ".").expanduser().resolve()
    canonical_env = os.environ.get(FRAMEWORK_DIR_ENV)
    resolved = find_framework_root(root)
    origin = current_origin()

    pointer = None
    manifest = root / MANIFEST_RELATIVE_PATH
    if manifest.is_file():
        pointer = read_framework_pointer(manifest)

    pointer_path = pointer.get("path") if pointer else None

    def _outside_workspace(p) -> bool:
        """True if p is outside the workspace root (i.e. the shared canonical)."""
        if p is None:
            return False
        try:
            Path(p).expanduser().resolve().relative_to(root)
            return False  # inside the workspace -> legacy clone
        except (ValueError, OSError):
            return True  # outside the workspace -> canonical

    # The env var is authoritative. If it is not set in the current process
    # (e.g. a shell predating `setx` after a one-time migration), fall back to
    # the recorded pointer so the status reflects the real architecture rather
    # than a stale shell environment.
    single_install = _outside_workspace(resolved) or _outside_workspace(pointer_path)

    expected_root = resolved if resolved is not None else (
        Path(pointer_path).expanduser() if pointer_path else None
    )
    advisory = None
    if expected_root is not None and origin is not None:
        expected = (expected_root / "harness" / "__init__.py").resolve()
        if origin != expected:
            advisory = (
                f"import origin {origin} != framework root {expected_root}; "
                f"run `pip install -e {expected_root}` once, or `ai-harness sync`"
            )
    return {
        "single_install": single_install,
        "framework_dir_env": canonical_env,
        "resolved_framework": str(resolved) if resolved else None,
        "import_origin": str(origin) if origin else None,
        "workspace_pointer": pointer,
        "advisory": advisory,
    }


def _section(fn, *args) -> Dict[str, Any]:
    """Run a status section; isolate failures so one bad section does not hide the rest."""
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 - status must never raise
        return {"error": f"{type(exc).__name__}: {exc}"}


def _project_section(project_root: Optional[str]) -> Dict[str, Any]:
    from harness.project import (
        LEGACY_MANIFEST_RELATIVE_PATH,
        MANIFEST_RELATIVE_PATH,
        HarnessProject,
    )

    root = Path(project_root or ".").expanduser().resolve()
    attached = (root / MANIFEST_RELATIVE_PATH).is_file() or (root / LEGACY_MANIFEST_RELATIVE_PATH).is_file()
    if not attached:
        return {"attached": False, "error": f"no ai-harness manifest found under {root}", "root": str(root)}
    project = HarnessProject.discover(project_root)
    manifest = project.manifest or {}
    task = manifest.get("task") or {}
    artifacts_dir = project.artifacts_dir if hasattr(project, "artifacts_dir") else "artifacts"
    return {
        "attached": True,
        "root": str(Path(project.root).resolve()) if getattr(project, "root", None) else str(Path(project_root or ".").resolve()),
        "manifest": str(project.manifest_path) if getattr(project, "manifest_path", None) else None,
        "task_config": manifest.get("task_config") or task.get("task_config"),
        "plugin_id": manifest.get("plugin_id") or task.get("plugin_id") or task.get("plugin"),
        "artifacts_dir": str(artifacts_dir),
    }


def _plugins_section(project_root: Optional[str]) -> Dict[str, Any]:
    """Installed task plugins, the active plugin, and the union of model names.

    After the B16 refactor, which model names a workspace accepts depends on
    its active plugin; this section makes that discoverable from one health
    command instead of trial-and-error.
    """
    from harness.model_registry import builtin_model_names
    from harness.plugins import list_task_plugins, load_task_plugin
    from harness.project import HarnessProject

    plugins = list_task_plugins()
    built_in = builtin_model_names()
    plugin_names: Dict[str, List[str]] = {}
    active_plugin_id = None
    project: Optional[HarnessProject] = None
    try:
        project = HarnessProject.discover(project_root or ".")
        active_plugin_id = project.plugin_id
    except Exception:  # noqa: BLE001 - not attached: report install only
        project = None
    active_names = built_in
    if project is not None and active_plugin_id and active_plugin_id != "default":
        try:
            from harness.plugins import TaskPluginContext
            from harness.task_spec import load_active_task_spec

            spec = load_active_task_spec(project.task_config_path)
            ctx = TaskPluginContext(
                project.root, project.task_config_path, spec, active_plugin_id
            )
            plugin = load_task_plugin(active_plugin_id, ctx)
            names = getattr(plugin, "model_names", None) or getattr(
                type(plugin), "model_names", None
            )
            if names:
                plugin_names[active_plugin_id] = sorted(str(n) for n in names)
                active_names = sorted(set(built_in) | set(plugin_names[active_plugin_id]))
        except Exception:  # noqa: BLE001 - plugin broken: surface the error
            plugin_names[active_plugin_id] = {
                "error": "active plugin failed to load; run `ai-harness plugins`"
            }
    return {
        "installed": plugins,
        "active_plugin_id": active_plugin_id,
        "model_names": active_names,
        "plugin_model_names": plugin_names,
    }


def _session_section(project_root: Optional[str]) -> Dict[str, Any]:
    """Latest agent-bridge session, if any. Cheap: only reads session JSON files."""
    from harness.project import (
        LEGACY_MANIFEST_RELATIVE_PATH,
        MANIFEST_RELATIVE_PATH,
        HarnessProject,
    )

    root = Path(project_root or ".").expanduser().resolve()
    if not ((root / MANIFEST_RELATIVE_PATH).is_file() or (root / LEGACY_MANIFEST_RELATIVE_PATH).is_file()):
        return {"active_session": None, "sessions_total": 0, "error": "project not attached"}
    project = HarnessProject.discover(project_root)
    root = Path(project.root if getattr(project, "root", None) else (project_root or "."))
    artifacts_dir = root / (project.artifacts_dir if hasattr(project, "artifacts_dir") else "artifacts")
    sessions_dir = artifacts_dir / "agent_sessions"
    if not sessions_dir.is_dir():
        return {"active_session": None, "sessions_total": 0}
    session_files = sorted(sessions_dir.glob("session_*.json"))
    if not session_files:
        return {"active_session": None, "sessions_total": 0}
    latest = session_files[-1]
    data = json.loads(latest.read_text(encoding="utf-8"))
    slim = {
        k: data.get(k)
        for k in (
            "session_id",
            "status",
            "goal",
            "consecutive_rejections",
            "compute_usage",
            "experiments_run_count",
        )
    }
    if slim.get("goal"):
        slim["goal"] = str(slim["goal"])[:300]
    runs = data.get("experiments_run") or []
    slim["experiments_run_last5"] = runs[-5:]
    return {"active_session": slim, "sessions_total": len(session_files)}


def _artifact_health_section(project_root: Optional[str]) -> Dict[str, Any]:
    """Count verified / drift-repairable / unverifiable runs under artifacts/.

    Distinguishes the three states so an agent knows when `ai-harness repair`
    will help (drift) versus when it won't (unverifiable)."""
    from harness.project import (
        LEGACY_MANIFEST_RELATIVE_PATH,
        MANIFEST_RELATIVE_PATH,
        HarnessProject,
    )
    from harness.repair import scan_artifacts

    root = Path(project_root or ".").expanduser().resolve()
    if not ((root / MANIFEST_RELATIVE_PATH).is_file() or (root / LEGACY_MANIFEST_RELATIVE_PATH).is_file()):
        return {
            "runs_total": 0, "verified": 0, "drifted_repairable": 0, "unverifiable": 0,
            "broken": [], "repair_hint": None, "error": "project not attached",
        }
    project = HarnessProject.discover(project_root)
    root = Path(project.root if getattr(project, "root", None) else (project_root or "."))
    artifacts_dir = root / (project.artifacts_dir if hasattr(project, "artifacts_dir") else "artifacts")
    if not artifacts_dir.is_dir():
        return {
            "runs_total": 0, "verified": 0, "drifted_repairable": 0, "unverifiable": 0,
            "broken": [], "repair_hint": None, "error": "artifacts dir missing",
        }

    scan = scan_artifacts(artifacts_dir)
    verified = len(scan["verified"])
    drifted = scan["drifted"]
    unverifiable = scan["unverifiable"]
    unmanifested = _count_unverified(artifacts_dir)
    runs_total = verified + len(drifted) + len(unverifiable) + unmanifested

    # `broken` keeps the old shape (top-5) for backward compatibility, but now
    # separates drift-repairable from genuinely unverifiable runs.
    broken: List[Dict[str, Any]] = []
    for item in drifted:
        if len(broken) < 5:
            broken.append({"exp_dir": item["exp_dir"], "kind": "drifted", "reason": item["reason"]})
    for item in unverifiable:
        if len(broken) < 5:
            broken.append({"exp_dir": item["exp_dir"], "kind": "unverifiable", "reason": item.get("reason", "")})

    repair_hint = None
    if drifted:
        repair_hint = (
            f"{len(drifted)} run(s) have artifact hash drift — "
            f"`ai-harness repair --check` previews the fix, `ai-harness repair --all` re-seals them."
        )
    return {
        "runs_total": runs_total,
        "verified": verified,
        "drifted_repairable": len(drifted),
        "unverifiable": len(unverifiable) + unmanifested,
        "broken": broken,
        "repair_hint": repair_hint,
    }


def _count_unverified(artifacts_dir: Path) -> int:
    """Count run folders lacking a manifest (they are invisible to validate_run)."""
    total = sum(1 for p in artifacts_dir.iterdir() if p.is_dir())
    with_manifest = sum(1 for p in artifacts_dir.iterdir() if p.is_dir() and (p / "artifact_manifest.json").is_file())
    return max(0, total - with_manifest)


def _cloud_section(project_root: Optional[str]) -> Dict[str, Any]:
    from pathlib import Path as _Path

    from harness.cloud_policy import UploadConsentStore
    from harness.environment_detector import EnvironmentDetector
    from harness.project import HarnessProject

    # One-shot CLI processes get nothing from the in-process TTL cache, so
    # attach a disk cache under the workspace's .ai-harness dir (advisory:
    # 120 s TTL, atomic write, fail-open). Workspaces without .ai-harness
    # (detached roots) skip it rather than creating the directory.
    disk_dir = None
    if project_root:
        candidate = _Path(project_root) / ".ai-harness"
        if candidate.is_dir():
            disk_dir = candidate
    env = EnvironmentDetector.get_full_status(disk_cache_dir=disk_dir)
    # keep only presence flags, not credentials.
    # Each provider reports readiness under different key names; using the
    # wrong key made an authenticated kaggle CLI report as unavailable,
    # which silently pushed agents to manual `kaggle kernels push`
    # (observed in the rsna-knee workspace: 22/22 manual run-output dirs).
    availability_keys = {
        "modal": ("installed", "has_credentials"),
        "kaggle": ("installed", "authenticated"),
        "docker": ("installed", "running"),
        "gpu": ("detected",),
        "llm": ("total_configured",),
    }
    accounts = {}
    for k, v in env.items():
        if isinstance(v, dict):
            keys = availability_keys.get(k, ("available", "detected"))
            accounts[k] = {"available": all(bool(v.get(key)) for key in keys)}
        else:
            accounts[k] = {"available": bool(v)}
    try:
        project = HarnessProject.discover(project_root)
        consent = UploadConsentStore(project).status()
    except Exception:  # noqa: BLE001 - consent requires attachment
        consent = None
    return {"accounts": accounts, "upload_consent": consent}


def _adoption_section(project_root: Optional[str]) -> Dict[str, Any]:
    """T5: adoption health — the human's at-a-glance bypass audit.

    The framework can only measure what flows through it; bypassed runs
    leave no trace by design. This section makes the blind spot visible:
    harness experiments vs manual run-output dirs vs agent sessions.
    """
    root = Path(project_root) if project_root else Path.cwd()
    if not (root / ".ai-harness").is_dir():
        return {"status": "not_attached"}
    artifacts = root / ".ai-harness" / "artifacts"
    experiments = 0
    quarantined_experiments = 0
    recovered_dirs = 0
    if artifacts.is_dir():
        for task_dir in artifacts.iterdir():
            if not task_dir.is_dir():
                continue
            for run in task_dir.iterdir():
                if run.is_dir() and (run / "artifact_manifest.json").is_file():
                    experiments += 1
            quar_dir = task_dir / "quarantine"
            if quar_dir.is_dir():
                for run in quar_dir.iterdir():
                    if run.is_dir() and (run / "artifact_manifest.json").is_file():
                        quarantined_experiments += 1
            try:
                src_payload = json.loads((task_dir / "imported_sources.json").read_text(encoding="utf-8"))
                if isinstance(src_payload, list):
                    recovered_dirs += sum(1 for r in src_payload if isinstance(r, dict))
            except (OSError, json.JSONDecodeError):
                pass
    sessions_total = 0
    sessions_dir = root / ".ai-harness" / "agent_sessions"
    if not sessions_dir.is_dir() and artifacts.is_dir():
        for task_dir in artifacts.iterdir():
            cand = task_dir / "agent_sessions"
            if cand.is_dir():
                sessions_dir = cand
                break
    if sessions_dir.is_dir():
        sessions_total = len(list(sessions_dir.glob("session_*.json")))
    bypassed = 0
    bypassed_dirs = 0
    try:
        from harness.hygiene import scan_workspace_hygiene

        findings = scan_workspace_hygiene(root).get("findings", [])
        bypass_findings = [f for f in findings if f.get("kind") == "bypassed_run_output"]
        bypassed = len(bypass_findings)
        bypassed_dirs = sum(int(f.get("dir_count") or 0) for f in bypass_findings)
    except Exception:  # noqa: BLE001 - advisory only
        bypassed = -1
    if bypassed > 0:
        verdict = "bypass_detected"
    elif experiments > 0:
        verdict = "healthy"
    else:
        verdict = "no_activity"
    return {
        "status": "ok",
        "experiments": experiments,
        "quarantined_experiments": quarantined_experiments,
        "bypassed_run_outputs": bypassed,
        "bypassed_run_output_dirs": bypassed_dirs,
        "recovered_run_output_dirs": recovered_dirs,
        "sessions": sessions_total,
        "verdict": verdict,
    }


def _task_capabilities_section(
    project_root: Optional[str], include_cloud: bool = True
) -> Dict[str, Any]:
    """Unified task capability discovery across data loading, scoring, execution, and submissions."""
    from harness.project import HarnessProject

    project: Optional[HarnessProject] = None
    try:
        project = HarnessProject.discover(project_root or ".")
        if not project.manifest_path.is_file():
            project = None
    except Exception:
        project = None

    if project is None:
        return {
            "attached": False,
            "capabilities": {
                "task_attachment": {
                    "state": "missing",
                    "reason": "Project workspace is not attached to AI Harness.",
                    "next_action": "Run `ai-harness attach` with your task config.",
                }
            },
        }

    spec = None
    spec_error = ""
    try:
        from harness.task_spec import load_active_task_spec
        spec = load_active_task_spec(project.task_config_path)
    except Exception as exc:  # noqa: BLE001
        spec = None
        spec_error = str(exc)

    if spec is None:
        return {
            "attached": True,
            "capabilities": {
                "task_contract": {
                    "state": "blocked",
                    "reason": f"Failed to load task specification: {spec_error}",
                    "next_action": "Fix YAML syntax or missing fields in configs/task.yaml",
                }
            },
        }

    plugin_caps: Dict[str, bool] = {}
    plugin_error: Optional[str] = None
    if project.plugin_id and project.plugin_id != "default":
        try:
            from harness.plugins import TaskPluginContext, load_task_plugin
            ctx = TaskPluginContext(project.root, project.task_config_path, spec, project.plugin_id)
            plugin = load_task_plugin(project.plugin_id, ctx)
            plugin_caps = plugin.capabilities()
        except Exception as exc:  # noqa: BLE001
            plugin_error = str(exc)
            plugin_caps = {}
    else:
        try:
            from harness.plugins import TaskPluginContext, load_task_plugin
            ctx = TaskPluginContext(project.root, project.task_config_path, spec, "default")
            plugin = load_task_plugin("default", ctx)
            plugin_caps = plugin.capabilities()
        except Exception:  # noqa: BLE001
            plugin_caps = {}

    if plugin_error:
        return {
            "attached": True,
            "capabilities": {
                "active_plugin": {
                    "state": "blocked",
                    "reason": f"Active plugin '{project.plugin_id}' failed to load: {plugin_error}",
                    "next_action": "Fix plugin entry point, contract signature, or missing dependencies.",
                }
            },
        }

    capabilities: Dict[str, Dict[str, Any]] = {}

    # 1. Data loading
    data_cfg = getattr(spec, "metadata", {}).get("data_config") or getattr(spec, "metadata", {}).get("data") or {}
    train_path_str = data_cfg.get("train_path") or data_cfg.get("train") or "dataset/train.csv"
    train_path = Path(train_path_str)
    if not train_path.is_absolute():
        train_path = project.root / train_path

    if plugin_caps.get("custom_data_loader"):
        capabilities["data_loading"] = {
            "state": "ready",
            "source": f"plugin:{project.plugin_id}",
        }
    elif train_path.exists():
        rel_path = str(train_path.relative_to(project.root)) if train_path.is_relative_to(project.root) else str(train_path)
        capabilities["data_loading"] = {
            "state": "ready",
            "source": rel_path,
        }
    else:
        capabilities["data_loading"] = {
            "state": "missing",
            "reason": f"Training dataset not found at '{train_path_str}'",
            "next_action": "Provide training dataset or implement custom data loader in TaskPlugin",
        }

    # 2. Custom scoring / Metrics
    metric_name = getattr(spec, "primary_metric", "unknown")
    if plugin_caps.get("custom_metrics"):
        capabilities["custom_scoring"] = {
            "state": "ready",
            "source": f"plugin:{project.plugin_id}",
            "metric": metric_name,
        }
    else:
        from harness.evaluation import metric_name as norm_metric_name
        is_known = False
        try:
            norm_name = norm_metric_name(metric_name)
            is_known = bool(norm_name)
        except Exception:
            is_known = False
        if is_known:
            capabilities["custom_scoring"] = {
                "state": "supported",
                "source": "built-in",
                "metric": metric_name,
            }
        else:
            capabilities["custom_scoring"] = {
                "state": "missing",
                "reason": f"Custom metric '{metric_name}' declared without evaluator",
                "next_action": "Implement a TaskPlugin evaluator",
            }

    # 3. Local execution
    capabilities["local_execution"] = {
        "state": "ready",
        "python": sys.version.split()[0],
    }

    # 4. Cloud execution (respects include_cloud flag)
    exec_meta = getattr(spec, "metadata", {}).get("execution", {})
    cloud_backend = exec_meta.get("backend", "local")
    if not include_cloud:
        capabilities["cloud_execution"] = {
            "state": "unprobed",
            "reason": "Cloud environment inspection disabled (--no-cloud)",
        }
    elif cloud_backend == "colab":
        from harness.cloud_policy import provider_preflight

        colab = provider_preflight(project, "colab")
        reason = None
        if not colab["cli_installed"]:
            reason = "Colab CLI not installed"
        elif not colab["authenticated"]:
            reason = "Colab CLI authentication unavailable"
        elif colab["internet"] is False:
            reason = "Colab cannot enforce offline execution"
        elif not colab["dataset"]["upload_consent"]:
            reason = "Current task data has no Colab upload consent"
        capabilities["cloud_execution"] = {"state": "blocked" if reason else "ready", "backend": "colab"}
        if reason:
            capabilities["cloud_execution"]["reason"] = reason
    else:
        from harness.environment_detector import EnvironmentDetector
        env = EnvironmentDetector.get_full_status()
        if cloud_backend == "kaggle":
            kaggle_cli = bool(env.get("kaggle", {}).get("installed"))
            kaggle_auth = bool(env.get("kaggle", {}).get("authenticated"))
            if kaggle_cli and kaggle_auth:
                capabilities["cloud_execution"] = {"state": "ready", "backend": "kaggle"}
            elif not kaggle_cli:
                capabilities["cloud_execution"] = {
                    "state": "blocked",
                    "backend": "kaggle",
                    "reason": "Kaggle CLI not installed",
                    "next_action": "Install kaggle CLI via pip install kaggle",
                }
            else:
                capabilities["cloud_execution"] = {
                    "state": "blocked",
                    "backend": "kaggle",
                    "reason": "Kaggle authentication unavailable",
                    "next_action": "Configure Kaggle credentials (~/.kaggle/kaggle.json or env vars)",
                }
        elif cloud_backend == "modal":
            modal_cli = bool(env.get("modal", {}).get("installed"))
            modal_auth = bool(env.get("modal", {}).get("has_credentials"))
            modal_ver = bool(env.get("modal", {}).get("version_supported", True))
            if modal_cli and modal_auth and modal_ver:
                capabilities["cloud_execution"] = {"state": "ready", "backend": "modal"}
            elif not modal_cli:
                capabilities["cloud_execution"] = {
                    "state": "blocked",
                    "backend": "modal",
                    "reason": "Modal CLI not installed",
                    "next_action": "Install modal CLI via pip install modal",
                }
            elif not modal_ver:
                capabilities["cloud_execution"] = {
                    "state": "blocked",
                    "backend": "modal",
                    "reason": "Modal CLI version unsupported",
                    "next_action": "Upgrade modal CLI",
                }
            else:
                capabilities["cloud_execution"] = {
                    "state": "blocked",
                    "backend": "modal",
                    "reason": "Modal token credentials not configured",
                    "next_action": "Run modal setup to authenticate",
                }
        else:
            has_kaggle = bool(env.get("kaggle", {}).get("installed") and env.get("kaggle", {}).get("authenticated"))
            has_modal = bool(env.get("modal", {}).get("installed") and env.get("modal", {}).get("has_credentials"))
            capabilities["cloud_execution"] = {
                "state": "ready" if (has_kaggle or has_modal) else "supported",
                "backend": "optional",
            }

    # 5. Submission
    if plugin_caps.get("submission_builder") and plugin_caps.get("submission_validator"):
        capabilities["submission"] = {
            "state": "ready",
            "source": f"plugin:{project.plugin_id}",
        }
    elif getattr(spec, "metadata", {}).get("submission") or getattr(spec, "metadata", {}).get("submission_spec"):
        capabilities["submission"] = {
            "state": "supported",
            "source": "declarative",
        }
    else:
        capabilities["submission"] = {
            "state": "missing",
            "reason": "No submission builder or declared submission spec",
            "next_action": "Declare submission in configs/task.yaml or implement build_submission in TaskPlugin",
        }

    return {"attached": True, "capabilities": capabilities}


def collect_status(project_root: Optional[str] = None, include_cloud: bool = True) -> Dict[str, Any]:
    """Assemble the full status payload. Never raises."""
    status: Dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "install": _section(_installed_info),
        "framework": _section(_framework_section, project_root),
        "project": _section(_project_section, project_root),
        "plugins": _section(_plugins_section, project_root),
        "task_capabilities": _section(_task_capabilities_section, project_root, include_cloud),
        "adoption": _section(_adoption_section, project_root),
        "session": _section(_session_section, project_root),
        "artifacts": _section(_artifact_health_section, project_root),
    }
    if include_cloud:
        status["cloud"] = _section(_cloud_section, project_root)
    return status


def render_markdown(status: Dict[str, Any]) -> str:
    """Short human-readable summary for terminal use."""

    def mark(ok: bool) -> str:
        return "\u2705" if ok else "\u2741"

    lines = ["# ai-harness status", ""]
    caps_data = status.get("task_capabilities", {})
    if isinstance(caps_data, dict) and caps_data.get("capabilities"):
        lines.append("## Task Capabilities")
        for cap_name, cap_info in caps_data["capabilities"].items():
            if isinstance(cap_info, dict):
                st = cap_info.get("state", "unknown")
                st_icon = "\u2705" if st in ("ready", "supported") else ("\u26a0\ufe0f" if st == "missing" else "\u274c")
                reason = f" ({cap_info['reason']})" if "reason" in cap_info else ""
                lines.append(f"- {st_icon} **{cap_name}**: `{st}`{reason}")
        lines.append("")
    inst = status.get("install", {})
    if inst.get("found"):
        lines.append(f"{mark(True)} install: {inst['package']} @ {inst['origin']}")
        if inst.get("version"):
            lines[-1] += f" (v{inst['version']})"
    else:
        lines.append(f"{mark(False)} install: {inst.get('error', 'not found')}")
    fw = status.get("framework", {})
    if fw.get("single_install"):
        lines.append(f"{mark(True)} framework: single-install @ {fw.get('resolved_framework')}")
    elif fw.get("resolved_framework"):
        lines.append(f"{mark(False)} framework: workspace-clone @ {fw.get('resolved_framework')}")
    if fw.get("advisory"):
        lines.append(f"         ⚠ {fw['advisory']}")
    proj = status.get("project", {})
    if proj.get("attached"):
        lines.append(f"{mark(True)} project: {proj['root']}")
        lines.append(f"         task={proj.get('task_config')} plugin={proj.get('plugin_id')}")
    else:
        lines.append(f"{mark(False)} project: {proj.get('error', 'not attached')}")
    sess = status.get("session", {})
    active = sess.get("active_session")
    if active:
        lines.append(f"{mark(True)} session: {active.get('session_id')} ({active.get('status')})")
    else:
        lines.append(f"{mark(False)} session: none (sessions_total={sess.get('sessions_total', 0)})")
    art = status.get("artifacts", {})
    if art.get("error"):
        lines.append(f"{mark(False)} artifacts: {art['error']}")
    elif art.get("drifted_repairable") or art.get("unverifiable") or art.get("broken"):
        lines.append(
            f"{mark(False)} artifacts: {art.get('verified', 0)} verified, "
            f"{art.get('drifted_repairable', 0)} drift-repairable, "
            f"{art.get('unverifiable', 0)} unverifiable (of {art.get('runs_total')})"
        )
        for item in art.get("broken", [])[:3]:
            kind = item.get("kind", "")
            lines.append(f"         - {item['exp_dir']} ({kind}): {item['reason'][:80]}")
        if art.get("repair_hint"):
            lines.append(f"         → {art['repair_hint']}")
    else:
        lines.append(f"{mark(True)} artifacts: {art.get('verified', 0)} verified runs")
    cloud = status.get("cloud")
    if cloud:
        accounts = cloud.get("accounts", {})
        flags = ", ".join(f"{k}={'ok' if v.get('available') else 'off'}" for k, v in accounts.items())
        lines.append(f"{mark(any(v.get('available') for v in accounts.values()))} cloud: {flags}")
    adoption = status.get("adoption", {})
    if adoption.get("status") == "ok":
        verdict = adoption.get("verdict", "?")
        ok = verdict in ("healthy", "bypass_detected") and adoption.get("bypassed_run_outputs", 0) == 0
        detail = (
            f"{adoption.get('experiments', 0)} experiments"
            + (f", {adoption.get('quarantined_experiments', 0)} quarantined" if adoption.get("quarantined_experiments") else "")
            + f", {adoption.get('sessions', 0)} sessions"
        )
        if adoption.get("recovered_run_output_dirs", 0) > 0:
            detail += f", {adoption['recovered_run_output_dirs']} recovered"
        if adoption.get("bypassed_run_outputs", 0) > 0:
            dirs = adoption.get("bypassed_run_output_dirs") or 0
            detail += f", **{dirs} bypassed run-output dirs**" if dirs else ", **bypassed run-output dirs**"
        lines.append(f"{mark(ok)} adoption: {detail} ({verdict})")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse

    # Called as a subcommand of `ai-harness`, argv has no leading "status".
    parser = argparse.ArgumentParser(prog="ai-harness status", description="Single-command install + workspace health report.")
    parser.add_argument("--project-root", default=None, help="Task workspace root (default: current dir / HARNESS_PROJECT_ROOT)")
    parser.add_argument("--json", action="store_true", help="Print raw JSON (default output)")
    parser.add_argument("--markdown", action="store_true", help="Print short human-readable summary")
    parser.add_argument("--no-cloud", action="store_true", help="Skip cloud/provider checks (faster, offline-friendly)")
    args = parser.parse_args(argv)
    status = collect_status(project_root=args.project_root, include_cloud=not args.no_cloud)
    if args.markdown:
        print(render_markdown(status))
    else:
        print(json.dumps(status, indent=2, ensure_ascii=False))
    # exit 0 if install + project OK; 2 otherwise so scripts can gate on it
    ok = bool(status.get("install", {}).get("found")) and bool(status.get("project", {}).get("attached"))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
