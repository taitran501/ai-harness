"""Stage and run an attached job through the official Google Colab CLI."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from textwrap import indent
import uuid
import zipfile

from harness.artifacts import publish_run_artifacts
from harness.cloud_policy import DEFAULT_COLAB_GPU
from harness.cloud_probe import probe_arguments, probe_relative_path, verify_probe_artifacts
from harness.data_bundle import BLOCKED_PATH_PARTS, stage_declared_data
from harness.hook_ref import ensure_hook_project_roots_on_sys_path
from harness.job_state import JOB_ID_PATTERN, update_worker_state
from harness.plugins import TaskPluginContext, load_task_plugin
from harness.task_spec import load_active_task_spec

COLAB_GPUS = ("T4", "L4", "G4", "H100", "A100")


def _colab_hf_token(task, *, dry_run):
    forward = ((task.get("runtime") or {}).get("colab") or {}).get("forward_hf_token", False)
    if not isinstance(forward, bool):
        raise ValueError("task.runtime.colab.forward_hf_token must be a boolean.")
    if not forward or dry_run:
        return None
    token = os.environ.get("HF_TOKEN", "")
    # OAuth access tokens are opaque. Accept visible ASCII without line breaks.
    if not re.fullmatch(r"[!-~]+", token):
        raise ValueError("Set a valid HF_TOKEN in the dispatcher's environment before starting Colab.")
    return token


def _stage_bundle(context, stage, identity, relative_artifacts, selection, gpu):
    project = context["project"]
    root = project.root
    workspace = stage / "workspace"
    workspace.mkdir()

    def copy_file(source, relative):
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise ValueError(f"Colab bundle file leaves the workspace: {relative}")
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    # Transfer only code, selected configuration, and explicitly declared inputs.
    # Copying the workspace wholesale could expose credentials or old run outputs.
    for tree in ("src", "scripts"):
        directory = root / tree
        if directory.is_dir():
            for source in directory.rglob("*.py"):
                relative = source.relative_to(root)
                if not any(part.startswith(".") or part in BLOCKED_PATH_PARTS for part in relative.parts):
                    copy_file(source, relative)
    for source in root.glob("*.py"):
        if not source.name.startswith("."):
            copy_file(source, source.name)
    config_paths = [
        project.task_config_path.relative_to(root).as_posix(),
        context["config_rel"],
        context["base_config_rel"] or "configs/base.yaml",
        ".ai-harness/project.yaml",
        f".ai-harness/research_execution/{identity['exp_id']}.json",
        "LICENSE",
    ]
    execution = context["cfg"].get("execution") or {}
    for definition in (execution, *(execution.get("pipeline") or [])):
        if isinstance(definition, dict) and definition.get("entrypoint"):
            entrypoint = Path(definition["entrypoint"])
            if entrypoint.is_absolute() or ".." in entrypoint.parts or any(
                part.startswith(".") or part in BLOCKED_PATH_PARTS for part in entrypoint.parts
            ) or entrypoint.suffix != ".py":
                raise ValueError(f"Unsupported Colab script entrypoint: {entrypoint}")
            config_paths.append(entrypoint.as_posix())
    for relative in config_paths:
        source = root / relative
        if source.is_file():
            copy_file(source, relative)

    extra_code = (((context.get("task") or {}).get("runtime") or {}).get("colab") or {}).get("bundle_files", [])
    if not isinstance(extra_code, list):
        raise ValueError("task.runtime.colab.bundle_files must be a list of Python paths.")
    for raw in extra_code:
        relative = Path(raw)
        if (relative.is_absolute() or PureWindowsPath(raw).drive or relative.suffix != ".py"
                or any(part.startswith(".") or part in BLOCKED_PATH_PARTS for part in relative.parts)):
            raise ValueError(f"Invalid Colab bundle file: {raw}")
        copy_file(root / relative, relative)

    framework = Path(__file__).resolve().parent
    shutil.copytree(framework, workspace / "harness", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "tests", ".*",
    ))
    if (framework.parent / "LICENSE").is_file():
        shutil.copy2(framework.parent / "LICENSE", workspace / "harness" / "LICENSE")
    data_dir = stage / "data"
    staged = stage_declared_data(project, data_dir)
    hashes = context["fingerprint"]["files"]
    if set(staged["manifest"]["files"]) != set(hashes):
        raise ValueError("Declared Colab data files changed after upload consent was verified.")
    for relative, expected in hashes.items():
        source = data_dir / relative
        if _file_sha256(source) != expected:
            raise ValueError(f"Colab data changed after upload consent was verified: {relative}")
        destination = workspace / relative
        if destination.exists():
            if _file_sha256(destination) != expected:
                raise ValueError(f"Colab data overlaps a different staged file: {relative}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.replace(destination)

    runtime = context["runtime"]
    for raw in runtime["bundle_files"]:
        source = Path(raw)
        copy_file(source, source.relative_to(root))
    install = runtime["plugin"].get("install")
    if install and install.get("type") == "wheel":
        source = Path(install["path"])
        destination = workspace / "runtime_files" / source.name
        destination.parent.mkdir()
        shutil.copy2(source, destination)
        install["path"] = destination.relative_to(workspace).as_posix()
    task_runtime = context["task"].get("runtime") or {}
    plan = {
        "identity": identity,
        "runtime": runtime,
        "requirement_check": task_runtime.get("requirement_check"),
        "relative_artifacts": relative_artifacts.as_posix(),
        "gpu": gpu,
        "run_kind": "probe" if selection else "full",
        "args": [
            "--project-root", ".", "--task-config", config_paths[0],
            "--config", context["config_rel"], "--job-id", identity["job_id"],
        ],
    }
    if context["base_config_rel"]:
        plan["args"].extend(["--base-config", context["base_config_rel"]])
    if selection:
        plan["args"].extend(probe_arguments(selection))
    (workspace / "colab-run.json").write_text(json.dumps(plan), encoding="utf-8")
    return Path(shutil.make_archive(str(stage / "workspace"), "zip", workspace))


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_result(archive, destination):
    with zipfile.ZipFile(archive) as bundle:
        names = set()
        for member in bundle.infolist():
            name = member.orig_filename
            key = name.casefold()
            if (
                key in names or "\\" in name or ":" in name or "\x00" in name
                or any(part in {"", ".", ".."} or part.rstrip(" .") != part
                       or PureWindowsPath(part).is_reserved() for part in name.split("/"))
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe Colab artifact archive member: {name}")
            names.add(key)
        bundle.extractall(destination)


def run_via_colab(
    config_path, *, project_root=None, job_id=None, gpu=None, detach=False,
    dry_run=False, effective_config=None, base_config=None, probe_spec=None,
    timeout_seconds=86400.0,
):
    from harness.cloud_runner import _prepare_remote_run, _sync_completed_run

    if detach:
        raise ValueError("Colab runs require an attached harness worker.")
    if job_id is not None and not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("Colab job IDs must start with 'job_' and use safe path characters.")
    gpu = (gpu or DEFAULT_COLAB_GPU).upper()
    if gpu not in (*COLAB_GPUS, "CPU"):
        raise ValueError(f"Unsupported Colab GPU {gpu!r}. Choose {', '.join(COLAB_GPUS)} or CPU.")
    context = _prepare_remote_run(
        config_path, "colab", project_root=project_root, effective_config=effective_config,
        base_config=base_config, probe_spec=probe_spec,
    )
    project = context["project"]
    exp_id = context["exp_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", exp_id):
        raise ValueError("Unsafe Colab experiment ID.")
    if context["model_resource_plan"].required_sources:
        raise ValueError("Colab does not support mounted model assets. Use a supported backend for this model plan.")
    hf_token = _colab_hf_token(context.get("task") or {}, dry_run=dry_run)
    if hf_token:
        from importlib.util import find_spec

        if find_spec("cryptography") is None:
            raise RuntimeError("Install ai-harness[colab] before forwarding HF_TOKEN.")
    if not dry_run and probe_spec is None:
        from harness.decision_rules import prepare_remote_research
        prepare_remote_research(project, context["config_rel"], effective_config=context["cfg"])
    run_id = job_id or f"job_colab_{uuid.uuid4().hex}"
    session = f"aih-{uuid.uuid4().hex[:20]}"
    relative_run = probe_relative_path(exp_id, run_id) if probe_spec else Path(exp_id)
    identity = {
        "job_id": run_id, "run_id": run_id, "task_id": context["task_id"],
        "exp_id": exp_id, "config_sha256": context["config_sha256"],
        "core_version": context["runtime"]["core"]["version"],
        "plugin_id": context["runtime"]["plugin"]["id"], "execution_provider": "colab",
    }
    relative_artifacts = project.artifacts_dir.relative_to(project.root) / relative_run
    fingerprint = context["fingerprint"]["fingerprint"]
    result = {"backend": "colab", "job_id": run_id, "exp_id": exp_id, "gpu": gpu,
              "upload_fingerprint": fingerprint}
    with tempfile.TemporaryDirectory(prefix="aih-colab-job_") as temporary:
        stage = Path(temporary)
        bundle = _stage_bundle(context, stage, identity, relative_artifacts, probe_spec, gpu)
        if dry_run:
            result.update(status="DRY_RUN", staged_bytes=bundle.stat().st_size)
            print(json.dumps(result, indent=2))
            return result

        executable = shutil.which("colab")
        if not executable:
            raise RuntimeError("The official Colab CLI is no longer on PATH.")
        cli_env = os.environ.copy()
        cli_env.pop("HF_TOKEN", None)
        remote = f"/content/{session}"
        # The upload parent already exists. The runtime's workspace is per job.
        remote_bundle = f"{remote}.zip"
        remote_result = f"{remote}-result.zip"
        private_key = f"{remote}-private.pem"
        public_key = f"{remote}-public.pem"
        launcher = stage / "launch.py"
        setup = (
            "import hashlib, os, subprocess, sys, zipfile\nfrom pathlib import Path, PureWindowsPath\n"
            f"workspace = Path({remote!r})\nworkspace.mkdir()\n"
            f"archive = Path({remote_bundle!r})\n"
            "with archive.open('rb') as stream:\n"
            f"    if hashlib.file_digest(stream, 'sha256').hexdigest() != {_file_sha256(bundle)!r}:\n"
            "        raise RuntimeError('Colab upload SHA-256 mismatch')\n"
            "with zipfile.ZipFile(archive) as bundle:\n"
            "    bundle.extractall(workspace)\n"
            "os.chdir(workspace)\n"
        )
        launch = (
            f"command = [sys.executable, '-u', '-m', 'harness.colab_runtime', {remote_result!r}]\n"
            "env = os.environ.copy()\n"
            "if token:\n"
            "    env['HF_TOKEN'] = token\n"
            "with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n"
            "                      env=env, text=True, encoding='utf-8', errors='replace') as worker:\n"
            "    for line in worker.stdout:\n"
            "        print(line.replace(token, '[REDACTED]') if token else line, end='', flush=True)\n"
            "    if worker.wait():\n"
            "        raise subprocess.CalledProcessError(worker.returncode, command) from None\n"
        )
        downloaded = stage / "result.zip"
        phase = "provisioning"
        try:
            if job_id and not probe_spec:
                update_worker_state(
                    project.root, job_id, status="RUNNING", provider_status="PROVISIONING",
                    remote_id=session, exp_id=exp_id, config_sha256=identity["config_sha256"],
                )
            accelerator = [] if gpu == "CPU" else ["--gpu", gpu]
            subprocess.run([executable, "new", "-s", session, *accelerator],
                           env=cli_env, check=True, timeout=300)
            phase = "upload"
            subprocess.run([executable, "upload", "-s", session, str(bundle), remote_bundle],
                           env=cli_env, check=True, timeout=1200)
            if hf_token:
                phase = "credential setup"
                from harness.colab_secret import seal

                key_setup = stage / "generate_key.py"
                key_setup.write_text(
                    setup +
                    "sys.path.insert(0, str(workspace))\n"
                    "from importlib.util import find_spec\n"
                    "if find_spec('cryptography') is None:\n"
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography>=41'], check=True)\n"
                    "from harness.colab_secret import generate_key\n"
                    f"generate_key({private_key!r}, {public_key!r})\n",
                    encoding="utf-8",
                )
                subprocess.run([executable, "exec", "-s", session, "-f", str(key_setup), "--timeout", "0"],
                               env=cli_env, check=True, timeout=180)
                local_public = stage / "public.pem"
                subprocess.run([executable, "download", "-s", session, public_key, str(local_public)],
                               env=cli_env, check=True, timeout=120)
                wrapped, nonce, ciphertext = seal(local_public, hf_token)
                prefix = (
                    "import os, subprocess, sys\n"
                    f"os.chdir({remote!r})\n"
                    f"sys.path.insert(0, {remote!r})\n"
                    "from harness.colab_secret import unseal\n"
                )
                credential = f"token = unseal({private_key!r}, {wrapped!r}, {nonce!r}, {ciphertext!r})\n"
            else:
                prefix, credential = setup, "token = None\n"
            phase = "execution"
            launcher.write_text(prefix + "def run_worker():\n" + indent(credential + launch, "    ")
                                + "run_worker()\n", encoding="utf-8")
            if job_id and not probe_spec:
                update_worker_state(project.root, job_id, status="RUNNING", provider_status="RUNNING")
            subprocess.run([executable, "exec", "-s", session, "-f", str(launcher), "--timeout", "0"],
                           env=cli_env, check=True, timeout=timeout_seconds)
            phase = "download"
            subprocess.run([executable, "download", "-s", session, remote_result, str(downloaded)],
                           env=cli_env, check=True, timeout=1200)
        except Exception as exc:
            # The agent CLI may already have exited, taking its monitor thread
            # with it. Persist a bounded diagnostic without provider output.
            if job_id and not probe_spec:
                detail = type(exc).__name__
                if isinstance(exc, subprocess.CalledProcessError):
                    detail += f", exit code {exc.returncode}"
                elif isinstance(exc, subprocess.TimeoutExpired):
                    detail += f", timeout {exc.timeout}s"
                update_worker_state(
                    project.root, job_id, status="FAILED", provider_status="FAILED",
                    error_message=f"Colab {phase} failed ({detail}). Check the harness job log before retrying.",
                )
            raise
        finally:
            try:
                subprocess.run([executable, "stop", "-s", session], env=cli_env, check=True, timeout=120)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Colab session cleanup could not be confirmed for {session}: {exc}", file=sys.stderr)

        source = stage / "result"
        _extract_result(downloaded, source)
        destination = project.root / relative_artifacts
        ensure_hook_project_roots_on_sys_path(project.root)
        spec = load_active_task_spec(project.task_config_path)
        plugin_id = project.plugin_id or "default"
        plugin = load_task_plugin(
            plugin_id, TaskPluginContext(project.root, project.task_config_path, spec, plugin_id),
        )
        if probe_spec:
            result.update(verify_probe_artifacts(source, expected=identity, selection=probe_spec))
        publish_run_artifacts(
            source, destination, task_spec=spec, plugin=plugin, expected=identity,
            project_root=project.root,
            run_kind="probe" if probe_spec else "full",
        )
        if not probe_spec:
            result.update(_sync_completed_run(project, exp_id))

    result.update(status="COMPLETED", identity_verified=True, artifacts_dir=str(destination), remote_id=session)
    if job_id and not probe_spec:
        update_worker_state(
            project.root, job_id, status="COMPLETED", provider_status="COMPLETED",
            result_metrics=result.get("result_metrics"), artifact_paths=result.get("artifact_paths"),
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
