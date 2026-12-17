# Kaggle CLI execution contract

Reviewed against official Kaggle CLI documentation/source on 2026-10-10.
Record `kaggle --version` when reporting a cloud failure. Local regression
tests do not establish that a real Kaggle GPU run succeeded.

## Installation and authentication

Current official documentation requires Python 3.11+ and recommends isolated
installation with `pipx install kaggle` or `uv tool install kaggle`. The harness
uses the executable on PATH; Kaggle need not be importable in its Python environment.

```powershell
kaggle --version
kaggle auth login
ai-harness attach --project-root . --task-config configs/task.yaml
ai-harness cloud preflight --project-root . --provider kaggle --config configs/exp001.yaml
```

Login is deliberate, outside tests. Official authentication options include
OAuth, `KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, and legacy `kaggle.json`.
Kernel/dataset IDs require a real account username, not `Kaggle OAuth`.
Username resolution checks `KAGGLE_USERNAME`, credential JSON in
`KAGGLE_CONFIG_DIR` and standard directories, then `kaggle config view`.
Credential presence in preflight is a readiness hint; expired tokens can still
be rejected by the provider command.

Sources: [installation/authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md),
[configuration](https://github.com/Kaggle/kaggle-cli/blob/main/docs/configuration.md).

## Data upload and internet policy

Add cloud settings to the existing task specification:

```yaml
task:
  data_config:
    train_path: dataset/train.csv
    split_file: splits/folds.csv
    license: YOUR_ACTUAL_KAGGLE_LICENSE_ID
  runtime:
    enable_internet: false
```

Select the license that actually applies; the harness does not invent one.
Consent is scoped to task/provider/data fingerprint, and changes to data invalidate it.

```powershell
ai-harness cloud consent --project-root . --provider kaggle --confirm-upload
python -m harness.cloud_runner --project-root . --backend kaggle --config configs/exp001.yaml
```

The consent command authorizes upload. Dataset create/version use
`--dir-mode zip --keep-tabular`; create omits `--public`. Version updates are
attempted only for existing-resource conflicts, not arbitrary auth/validation failures.
CLI output reporting a dataset creation error is rejected even if its exit code
is zero. Upload processing is asynchronous: the harness waits for
`kaggle datasets status owner/dataset-slug` to report `ready` before dispatching
the new dataset. Processing failure or timeout stops the dispatch.

Set `task.data_config.kaggle_dataset_slug: owner/dataset-slug` to use an existing
Kaggle dataset without uploading local data. Local input/split validation still
applies. Without a harness data manifest, the compatibility layout is `dataset/`
and `splits/`, with flat files copied into `dataset/`. Other layouts require a
matching adapter or a harness-created data bundle.

Sources: [dataset commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md),
[metadata and license IDs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md).

### Dependency version policy in the kernel

With `enable_internet: false`, the kernel runs `ensure_dependencies` before
training and checks the bundle's pinned requirements against the platform
image (Python 3.13, pandas 2.x as of 2026-10). Unsatisfied pins raise with the
detected image versions, e.g.:

```
RuntimeError: Kaggle internet is disabled and the image does not satisfy:
pandas>=3.0.0 (detected: pandas=2.2.2), xgboost==3.2.0 (detected: xgboost=not installed).
Supply these versions in the image, enable task.runtime.enable_internet,
or set task.runtime.requirement_check to warn/off.
```

`task.runtime.requirement_check` selects the gate behavior:

| Mode | Offline, unsatisfied pin | Online |
|---|---|---|
| `strict` (default) | Raise with detected versions (fail fast, no wasted kernel) | pip-install missing, then re-verify and raise if still unsatisfied |
| `warn` | Log a WARNING with detected versions, continue with image versions | Install missing, log a WARNING instead of raising if still unsatisfied |
| `off` | Skip the version gate and any install (detected versions are logged) | Same — no gate, no install |

Use `warn` when the task code is compatible with the image versions and the
pins exist only for reproducibility of the local environment; use `off` for
custom images that vendor their own versions. The mode is validated at
dispatch and pinned into the bundle's `ai-harness-runtime.json`. The same
function also runs in local remote-emulation paths; the default `strict`
behavior is unchanged.

## Remote execution

1. Packaging emits `kernel-metadata.json`, `run_kaggle.py` (`kernel_type: script`),
   `code-bundle.json`, and a code ZIP with dataset metadata. The default script
   loads the ZIP from a separate private input dataset, so kernel version source
   and dashboard previews contain no large Base64 literal. An adjacent ZIP alone
   is not uploaded by `kaggle kernels push`; dispatch uploads the code dataset,
   waits for it to be ready, then pushes the kernel with both input sources.
   Training data continues to use the separately consented dataset.
2. Title and slug are generated together. Harness slugs use ASCII, are bounded
   to 50 characters with a hash suffix when needed, and include a dispatch ID.
   Polling reads the submitted metadata ID rather than reconstructing it from
   ambient task state. Private kernels and internet disabled are defaults;
   the current generator enables GPU.
3. Code and training execute in a temporary workspace outside the saved output
   directory. The selected mount is `/kaggle/input/<dataset-slug>`; a missing
   mount fails explicitly instead of selecting another dataset. Nested paths
   such as `/kaggle/input/datasets/<owner>/<dataset-slug>` are also resolved by
   the selected slug/owner; ambiguous mounts fail.
4. `aih-data-bundle.json` lists workspace-relative files. Restoration accepts
   expanded directories or `<directory>.zip` uploads. Only listed files enter
   the run workspace. ZIPs store paths relative to the uploaded directory.
5. Dependency checks use distribution versions, not import names: `scikit-learn`
   and `PyYAML` differ from their Python modules. Pins are checked even for
   installed packages. Missing/mismatched versions with internet disabled fail
   before training. Explicit `task.runtime.enable_internet: true` permits pip;
   failures propagate and versions are rechecked. Adapter wheels install with
   `--no-deps` after dependency verification.
6. Training runs with `python -u -m harness.runner` and explicit project/task/config
   arguments. Fold progress is flushed. All files in the sealed run manifest
   are exported once into the saved output root, with job/task/config identity
   added to the manifest and sealed file hashes preserved.

Exact local pins can differ from Kaggle's image. Offline execution requires an
image that already satisfies the runtime contract and any required bundled
adapter wheel. Pins are not silently relaxed, and internet is not enabled implicitly.
Original code, input data, and nested run artifacts stay outside the saved output
root so the importer receives one manifest rather than duplicate copies.

### Compact script source across versions

The default `task.runtime.kaggle_bundle_mode` is `dataset`. Code/config ZIPs use
sorted entries and fixed timestamps: unchanged contents produce the same SHA-256
and reuse the same private `owner/aih-code-<hash-prefix>` dataset. Changed contents
use a new code dataset; existing code datasets are never versioned or overwritten.
The mounted ZIP filename contains a compact SHA-256 hash prefix to prevent path overflow on Windows MAX_PATH limits. The script requires exactly
one matching file and verifies its full 64-character SHA-256 before extraction or dependency setup,
so a missing, ambiguous or changed input fails before training. Mounted inputs
also work with kernel internet access disabled.

No notebook format or UI-specific folding is required. The code ZIP carries the
workspace/core license files when available; dataset metadata retains author
rights using Kaggle's recognized custom license identifier (`other`) with full description rather than assigning the task data's license to code.
One private dataset is created per distinct bundle, with unchanged bundles reused.

For a generated package, use the dashboard's bundle-aware command:

```powershell
python -m harness.templates.kaggle_template push-package --path "path/to/staged-package"
```

This uploads/reuses the private code input, waits for processing, then calls
`kaggle kernels push`. Running the raw kernel push alone requires that its code
dataset already exists and is ready. Normal `harness.cloud_runner` dispatch does
these steps automatically. Preview generation only stages local files.

Set `task.runtime.kaggle_bundle_mode: embedded` to retain the legacy self-contained
script when a separate code dataset is unsuitable. That mode still displays the
Base64 payload in Kaggle's raw version source; wrapping or moving the string does
not remove it. Existing published versions are unchanged by this generator fix.

Sources: [kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md),
[private dataset uploads](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md),
[dataset metadata and licenses](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md),
[CLI implementation](https://github.com/Kaggle/kaggle-cli/blob/main/src/kaggle/api/kaggle_api_extended.py).

## Polling and recovery

```powershell
kaggle kernels status owner/submitted-kernel-slug
kaggle kernels files owner/submitted-kernel-slug
kaggle kernels output owner/submitted-kernel-slug -p downloaded-output
```

Push success means submission, not completed training. The harness waits through
queued/running states and parses the quoted status field, so words such as
`error` in the kernel name cannot change status. Nonzero CLI exits are errors.
Without a version suffix, status/output refer to the latest run: use the
submitted ID recorded in the job. Current CLI documentation also describes
explicit `owner/kernel/version` references, pagination and output filtering.

Output recovery first uses the public `KaggleApi.kernels_output` method, which
handles pagination and HTTP errors. Its filter selects root-level filenames,
including `metrics.json` and `artifact_manifest.json`; filtering by experiment
ID would exclude those files. If the SDK is absent or fails, partial files are
discarded and the CLI retries with a bounded subprocess timeout. Unit tests mock
both paths, so API authentication cannot run while testing imports.

**SDK compatibility & retry (PR #51):** `harness/kaggle_compat.py` exposes a
unified `KaggleClient` facade over whichever Kaggle SDK is installed
(`kagglesdk` preferred, `kaggle` legacy fallback). It normalises attribute
names (legacy camelCase → canonical snake_case) so agents don't need to know
which SDK is in use. `retry_with_backoff(fn, max_attempts=5, base_delay=1.0,
max_delay=60.0)` wraps transient-error-prone calls (429 rate limits, 5xx,
timeouts) with exponential backoff; `kernels_output` and `kaggle kernels
status` CLI polling are both wrapped so a single 429 doesn't abort the whole
download or status poll.

**Lost polling and expired auth:** a rejected credential (401/403, expired
access token, missing `kaggle.json`) is classified as `AUTH_ERROR`, separate
from transient `ERROR`. Polling stops after three consecutive auth failures
(ten for transient errors). The kernel keeps running on Kaggle, so the worker
records the job as `RUNNING` with `provider_status=AUTH_ERROR` (or `POLL_LOST`)
instead of `FAILED`. `wait_cloud_job` then returns `FAILED` with re-auth
guidance. Run `kaggle auth login` and call
`ai-harness-agent act --action wait_cloud_job --job-id <job_id>` again. Recovery
reprobes the provider (at most every 15 s per job) and imports output through
the identity-checked path below.

A job that an older worker already marked `FAILED` can be reopened with
`wait_cloud_job --job-id <job_id> --reattach` (also accepted by
`inspect_cloud_job`). Reattach probes Kaggle first. It reopens only an
unverified `FAILED` Kaggle job whose kernel is `QUEUED`, `RUNNING` or
`COMPLETED`, appends the prior failure to `reattach_history`, and returns the
budget-ledger reservation to `RESERVED` so the final wall time is recorded once.
If Kaggle reports `FAILED`/`CANCELLED` or status cannot be read, nothing
changes. Never download kernel outputs by hand into `.ai-harness/artifacts`.

Import requires exactly one manifest v2, matching job/task/experiment/config
identity, completed full validation, required evidence files and valid hashes.
Failed downloads, partial output, multiple manifests and identity mismatches
are rejected. Existing experiment evidence is never overwritten. Dashboard
recovery passes its attached project root explicitly to the importer.

Source: [kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## Submission dispatch and score polling

The host hook blocks the raw `kaggle competitions submit` / `kaggle kernels push`
*shell* commands. The harness-native alternative is the in-process dispatch path,
which drives the Kaggle API internally via the `KaggleClient` facade so every
dispatch is attributable and auditable:

```powershell
# Submit + get the submission ref (standard, or code competition with a kernel)
ai-harness submission dispatch <competition> <submission.csv> -m "Exp 22"
ai-harness submission dispatch <competition> submission.csv -m "Exp 22" \
    --kernel owner/kernel --kernel-version 3

# One-shot status check, or poll until the score lands, or show the best scored
ai-harness submission status <competition> <ref>
ai-harness submission watch <competition> <ref> --timeout 1800 --poll 15
ai-harness submission latest <competition>
```

For code competitions the file argument is the name of the output the kernel
wrote under `/kaggle/working` (e.g. `submission.csv`), not a local path. The
gate fetches that output from the named, completed kernel version itself
(`--kernel-version` is required), stores it under
`.ai-harness/kernel_outputs/<owner>__<slug>/v<N>/<sha256>/`, and authorizes the
dispatch only if its bytes equal the submission built from the sealed run's
test predictions (`--exp-id`). The receipt records the kernel, version and an
`output_binding` digest, and Kaggle is asked to submit exactly that version.
Refusal codes: `KERNEL_VERSION_REQUIRED`, `KERNEL_VERSION_NOT_COMPLETE`,
`KERNEL_OUTPUT_MISSING`, `KERNEL_OUTPUT_UNAVAILABLE` (provider error or an SDK
without version addressing), `INVALID_KERNEL_OUTPUT_NAME`,
`PAYLOAD_EVIDENCE_MISMATCH` (the kernel did not reproduce the sealed run's
predictions byte for byte).

Every refused dispatch is appended to
`.ai-harness/submission_gate_rejections.jsonl`, and refusals not yet followed
by an authorized dispatch appear in the agent context HUD, so a resumed agent
fixes the cause instead of reaching for raw provider APIs.

`watch` uses adaptive polling (start at `--poll` seconds, grow 1.5x per round,
cap at `--max-poll`) — the in-process equivalent of the native `--wait`. Every
action prints a JSON payload (the dispatch ref, the status/score, or the best
scored submission) so agents can read the result programmatically.

Wrapping a local notebook into a Kaggle kernel is the same first-class story —
no hand-written `build_expXXX.py` wrappers:

```powershell
ai-harness dispatch-kernel my_notebook.ipynb \
    --kernel-id owner/exp048 --title "Exp048: Ensemble" \
    --machine-shape KaggleGPU --dataset owner/dataset
```

`dispatch-kernel` stages the notebook + a generated `kernel-metadata.json`
(machine shape, dataset/competition/kernel/model sources, internet) into a temp
dir and pushes via `KaggleClient.kernels_push`, returning the kernel
ref/URL/version (and any `invalid_*` source warnings).

## Regressions and verification

Commits `492211c` and `a150799` added embedding/metadata fixes and corrected Python
literals. Remaining failures covered here: long experiment titles; distribution
name confusion; ignored pins/swallowed pip errors; ZIP paths treated as expanded
directories; duplicate output manifests; status polluted by kernel names;
and imports discovering the wrong workspace. The old bundle test still expected
a standalone `code_bundle.zip` and needed updating too.

`tests/test_kaggle_runtime.py` executes the generated script with the real runner
on a synthetic two-fold dataset, including archived data and one valid output
manifest. Provider operations are mocked: no upload or remote GPU job occurs.
Auth-helper tests mock browser launch and OAuth process creation, preventing
Modal/Kaggle login popups during the full suite.

```powershell
python -m unittest tests.test_kaggle_runtime
python -m unittest discover -s tests -p "test_*.py"
```

Run repository-wide integration tests in a disposable workspace because some
tests mutate configs/artifacts. Live verification still requires an authorized
account, consented data and a bounded remote smoke run.

## Atomic output import and retries

Downloads remain private transport staging until one unambiguous manifest has
been selected and the shared `publish_run_artifacts` validator accepts its identity,
metrics, scope, predictions and full file/hash inventory. The publisher copies to
private staging on the destination filesystem and atomically publishes without
replacement. An exact retry returns `already_present`; a different or empty
existing destination is a preserved conflict. A failed download, verification or
publication never deletes a pre-existing final directory. `force_import` cannot
override hashes, task/run identity, scope or destination conflicts. Provider calls
remain outside publication; local regression mocks do not establish live cloud
execution quality.
