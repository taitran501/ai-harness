"""Worker entry point inside a workspace staged by the Colab dispatcher."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from harness.artifacts import validate_run
from harness.kaggle_runtime import ensure_dependencies


def _verify_no_token(run, files, token):
    marker = token.encode("ascii")
    for relative in files:
        with (run / relative).open("rb") as stream:
            tail = b""
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                window = tail + chunk
                if marker in window:
                    raise RuntimeError("An artifact contains HF_TOKEN. Colab result export aborted.")
                tail = window[-(len(marker) - 1):]


def main(output):
    hf_token = os.environ.pop("HF_TOKEN", None)
    root = Path.cwd()
    plan = json.loads((root / "colab-run.json").read_text(encoding="utf-8"))
    if plan["gpu"] != "CPU":
        listing = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True,
        ).strip()
        print(f"Colab accelerator: {listing}", flush=True)
        if plan["gpu"].casefold() not in listing.casefold():
            raise RuntimeError(f"Requested {plan['gpu']} but Colab provisioned {listing}")

    ensure_dependencies(
        plan["runtime"], enable_internet=True, requirement_check=plan["requirement_check"],
    )
    env = {**os.environ, "AI_HARNESS_REMOTE_KERNEL": "1", "HARNESS_PROJECT_ROOT": str(root)}
    if hf_token:
        env["HF_TOKEN"] = hf_token
    subprocess.run([sys.executable, "-u", "-m", "harness.runner", *plan["args"]],
                   check=True, env=env)
    run = root / plan["relative_artifacts"]
    identity = plan["identity"]
    config = root / plan["args"][plan["args"].index("--config") + 1]
    if hashlib.sha256(config.read_bytes()).hexdigest() != identity["config_sha256"]:
        raise RuntimeError("Colab experiment config differs from the dispatched experiment.")
    manifest = validate_run(
        run, expected={key: identity[key] for key in ("run_id", "exp_id", "plugin_id")},
        _run_kind=plan["run_kind"],
    )
    manifest.update(identity)
    metadata = json.dumps(manifest, indent=2)
    if hf_token:
        if hf_token in metadata:
            raise RuntimeError("The artifact manifest contains HF_TOKEN. Colab result export aborted.")
        _verify_no_token(run, manifest["files"], hf_token)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as bundle:
        for relative in sorted(manifest["files"]):
            bundle.write(run / relative, relative)
        bundle.writestr("artifact_manifest.json", metadata)


if __name__ == "__main__":
    main(sys.argv[1])
