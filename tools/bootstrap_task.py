#!/usr/bin/env python3
"""Preview and initialize a single-target competition workspace without replacing files."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from harness.onboarding import is_framework, stage_attachment, workspace_path
from harness.project import MANIFEST_RELATIVE_PATH
from harness.task_spec import load_dataframe_file


def extract_context_from_markdown(task_md_path: Path) -> Dict[str, Any]:
    """Extract key-value task attributes from a markdown context document."""
    if not task_md_path.exists():
        return {}

    content = task_md_path.read_text(encoding="utf-8")
    extracted: Dict[str, Any] = {}

    patterns = {
        "name": [
            r"\*\*Competition\s*(?:/\s*Benchmark)?\s*Name\*\*:\s*([^\n\r]+)",
            r"#\s*Competition(?:\s*Name)?:\s*([^\n\r]+)",
        ],
        "platform": [
            r"\*\*Platform\*\*:\s*([^\n\r]+)",
        ],
        "modality": [
            r"\*\*Modality\*\*:\s*([^\n\r]+)",
        ],
        "task_type": [
            r"\*\*Task\s*Type\*\*:\s*([^\n\r]+)",
        ],
        "target_columns": [
            r"\*\*Target\s*Columns?\*\*:\s*([^\n\r]+)",
        ],
        "id_column": [
            r"\*\*Primary\s*ID\s*Column\*\*:\s*([^\n\r]+)",
            r"\*\*ID\s*Column\*\*:\s*([^\n\r]+)",
        ],
        "group_column": [
            r"\*\*Anti-Leakage\s*Group\s*Column\*\*:\s*([^\n\r]+)",
            r"\*\*Group\s*Column\*\*:\s*([^\n\r]+)",
        ],
        "primary_metric": [
            r"\*\*Primary\s*Metric\*\*:\s*([^\n\r]+)",
            r"\*\*Evaluation\s*Metric\*\*:\s*([^\n\r]+)",
        ],
        "direction": [
            r"\*\*Optimization\s*Direction\*\*:\s*([^\n\r]+)",
        ],
        "split_strategy": [
            r"\*\*(?:Split|Validation)\s*Strategy\*\*:\s*([^\n\r]+)",
        ],
        "submission_file": [
            r"\*\*Submission\s*File\s*Name\*\*:\s*([^\n\r]+)",
        ],
    }

    for key, regexes in patterns.items():
        for pattern in regexes:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                val = match.group(1).strip()
                # Clean brackets or comments
                val = re.sub(r"\[.*?\]", "", val).strip()
                val = val.strip("`'\"")
                if val and val.lower() not in ("none", "n/a", "null", ""):
                    extracted[key] = val
                break

    return extracted


def find_data_files(dataset_dir: Path) -> Dict[str, Optional[Path]]:
    """Scan dataset directory and group candidate files into train, test, and sample submission."""

    all_files: List[Path] = []
    exts = (".csv", ".tsv", ".parquet", ".pq", ".feather", ".jsonl", ".json", ".sqlite", ".db")
    for root, folders, files in os.walk(dataset_dir):
        folders[:] = [name for name in folders if not name.startswith(".")]
        for f in files:
            if f.startswith("."):
                continue
            p = Path(root) / f
            if p.suffix.lower() in exts:
                all_files.append(workspace_path(dataset_dir, p))

    groups = {"train": [], "test": [], "sample_submission": [], "other": []}
    for path in sorted(all_files):
        name = path.stem.lower()
        if "submission" in name or "sample_sub" in name:
            groups["sample_submission"].append(path)
        elif "test" in name:
            groups["test"].append(path)
        elif "train" in name:
            groups["train"].append(path)
        else:
            groups["other"].append(path)
    alternatives = groups.pop("other")
    if not groups["train"]:
        groups["train"] = alternatives
    for role, files in groups.items():
        if len(files) > 1:
            raise ValueError(f"Multiple {role} files. Select an unambiguous --dataset or provide a task contract.")
    return {role: files[0] if files else None for role, files in groups.items()}


def analyze_dataset_schema(df: pd.DataFrame, context: Dict[str, Any], *,
                           test_columns=None, submission_columns=None) -> Dict[str, Any]:
    """Resolve a reviewable proposal. Never take a positional column as the target."""
    from harness.evaluation import (GENERIC_ALLOWED_METRICS, canonical_direction_conflicts,
                                    default_metric_direction, metric_name)

    cols = list(df.columns)
    if not all(isinstance(c, str) for c in cols):
        raise ValueError("Use named string columns or a custom task contract.")
    if context.get("split_strategy", "kfold").lower() not in {"kfold", "groupkfold", "group_kfold"}:
        raise ValueError("Custom validation strategy declared. Preserve it in a task contract before attaching.")
    for key in ("id_column", "group_column", "target_columns"):
        if context.get(key) and context[key] not in cols:
            raise ValueError(f"Check {key} in the training data. Bootstrap needs a single declared column. "
                             "For multiple targets use a custom task contract.")
    id_col = context.get("id_column")
    if not id_col:
        candidates = [c for c in cols if (c.lower() in {"id", "uid", "uuid", "passengerid"}
                      or c.lower().endswith("_id")) and df[c].is_unique
                      and c not in (context.get("target_columns"), context.get("group_column"))]
        if submission_columns:
            candidates = [c for c in candidates if c in submission_columns]
        if len(candidates) != 1:
            raise ValueError("Specify **ID Column** in the task description. No unambiguous identifier found.")
        id_col = candidates[0]
    if df[id_col].isna().any() or not df[id_col].is_unique:
        raise ValueError("Training IDs must be unique and present.")
    if any(header is not None and id_col not in header for header in (test_columns, submission_columns)):
        raise ValueError("ID Column missing from test or submission. Review the output mapping.")

    group_col = context.get("group_column")
    if not group_col:
        groups = [c for c in cols if c not in (id_col, context.get("target_columns")) and
                  c.lower() in {"group", "group_id", "cluster", "patient_id", "user_id", "session_id", "video_id"}]
        if len(groups) > 1:
            raise ValueError("Multiple possible groups. Review **Group Column** or use a custom split.")
        group_col = groups[0] if groups else None
    if group_col and (df[group_col].isna().any() or df[group_col].nunique() < 2):
        raise ValueError("Grouped validation needs at least two groups and no missing group IDs.")
    if not group_col and context.get("split_strategy", "").lower() in {"groupkfold", "group_kfold"}:
        raise ValueError("Grouped validation requires **Group Column**.")

    target_col = context.get("target_columns")
    source = "task description"
    possible = [c for c in cols if c not in (id_col, group_col)]
    if test_columns is not None:
        possible = [c for c in possible if c not in test_columns]
        source = "task description and train-only column" if target_col else "train-only column"
    elif not target_col:
        possible = [c for c in possible if c.lower() in {"target", "label", "class", "outcome", "ground_truth", "y"}]
        source = "conventional column name"
    if not target_col:
        if len(possible) != 1:
            raise ValueError("Specify **Target Column** after reviewing train/test. No unique target was found.")
        target_col = possible[0]
    if target_col not in possible or id_col == group_col:
        raise ValueError("Conflicting ID, group or target, or target present in test. Review the data contract.")
    if submission_columns is not None:
        outputs = [c for c in submission_columns if c != id_col]
        if outputs != [target_col]:
            raise ValueError("Sample submission differs from target. Define its output mapping in a custom task contract.")
        source += " and matching submission column"
    if any(c.lower() in {"fold", "fold_id", "cv_fold"} for c in cols):
        raise ValueError("Existing fold column found. Preserve the split in a custom task contract.")
    if df[target_col].isna().any() or df[target_col].nunique() < 2:
        raise ValueError("Review missing or constant labels before bootstrap.")
    metric = context.get("primary_metric")
    if not metric:
        raise ValueError(f"Proposed target {target_col!r} from {source}. "
                         "Specify **Primary Metric** from the official rules in the local Markdown file.")

    # 4. Resolve Modality
    modality = context.get("modality")
    if not modality:
        text_cols = []
        for c in cols:
            if c not in (id_col, group_col, target_col) and pd.api.types.is_string_dtype(df[c].dtype):
                sample_lens = df[c].dropna().astype(str).str.len()
                if len(sample_lens) > 0 and sample_lens.mean() > 40:
                    text_cols.append(c)
        modality = "text" if text_cols else "tabular"

    # 5. Resolve Task Type & Classes
    task_type = context.get("task_type")
    classes: List[str] = []
    if not task_type:
        y_valid = df[target_col].dropna()
        n_unique = y_valid.nunique()
        if metric_name(metric) in GENERIC_ALLOWED_METRICS["regression"] and pd.api.types.is_numeric_dtype(y_valid):
            task_type = "regression"
        elif n_unique <= 2:
            task_type = "binary_classification"
            classes = [str(x) for x in sorted(y_valid.unique().tolist())]
        elif n_unique <= 50 and (pd.api.types.is_string_dtype(y_valid.dtype) or pd.api.types.is_integer_dtype(y_valid)):
            task_type = "multiclass_classification"
            classes = [str(x) for x in sorted(y_valid.unique().tolist())]
        else:
            task_type = "regression"

    if task_type in {"binary_classification", "multiclass_classification"} and not classes:
        classes = [str(x) for x in sorted(df[target_col].dropna().unique().tolist())]

    if modality not in {"text", "tabular"} or task_type not in {
        "binary_classification", "multiclass_classification", "regression"
    }:
        raise ValueError("Use a custom task contract for this modality or task type.")
    if task_type == "binary_classification" and len(classes) != 2:
        raise ValueError("Binary classification requires exactly two labels.")
    if task_type == "regression" and not pd.api.types.is_numeric_dtype(df[target_col]):
        raise ValueError("Regression needs numeric targets.")
    if metric_name(metric) not in GENERIC_ALLOWED_METRICS[task_type]:
        raise ValueError(f"Check **Task Type** and **Primary Metric**. {metric!r} is unsupported for {task_type}.")
    direction = context.get("direction") or default_metric_direction(metric)
    if direction not in {"maximize", "minimize"} or canonical_direction_conflicts(metric, direction):
        raise ValueError(f"Check **Optimization Direction** for {metric}.")
    if classes and df[target_col].value_counts().min() < 2:
        raise ValueError("Each class needs at least two examples for a classification baseline.")

    # 7. Resolve Fold Count
    num_folds = 5
    if group_col and group_col in df.columns:
        n_groups = df[group_col].nunique()
        num_folds = min(5, n_groups)
    elif task_type in ("binary_classification", "multiclass_classification"):
        y_valid = df[target_col].dropna()
        if len(y_valid.value_counts()) > 0:
            min_class = int(y_valid.value_counts().min())
            num_folds = min(5, min_class)
    num_folds = min(num_folds, len(df))
    num_folds = max(2, num_folds) if len(df) >= 2 else 1

    return {
        "id_column": id_col,
        "group_column": group_col,
        "target_column": target_col,
        "modality": modality,
        "task_type": task_type,
        "classes": classes,
        "primary_metric": metric,
        "direction": direction,
        "num_folds": num_folds,
        "target_source": source,
    }


def generate_task_yaml(
    task_name: str,
    platform: str,
    schema: Dict[str, Any],
    train_rel_path: str,
    output_path: Path,
) -> Dict[str, Any]:
    """Construct UniversalTaskSpec compatible YAML definition."""
    task_dict = {
        "task": {
            "name": task_name,
            "platform": platform,
            "task_type": schema["task_type"],
            "modality": schema["modality"],
            "primary_metric": schema["primary_metric"],
            "direction": schema["direction"],
            "description": f"Proposed task for review: {task_name}.",
            "baseline_anchor": {"default_exp_id": "exp000_baseline"},
            "data_config": {
                "train_path": train_rel_path,
                **schema.get("other_paths", {}),
                "id_column": schema["id_column"],
                "target_column": schema["target_column"],
            },
            "inputs": [{"name": "features", "type": "text" if schema["modality"] == "text" else "tabular", "source_columns": schema.get("feature_columns", [])}],
            "subtasks": [
                {
                    "id": schema["target_column"],
                    "name": schema["target_column"],
                    "task_type": schema["task_type"],
                    "column": schema["target_column"],
                    "primary_metric": schema["primary_metric"],
                    "direction": schema["direction"],
                    "weight": 1.0,
                    "classes": schema["classes"],
                }
            ],
            "validation": {
                "strategy": "kfold",
                "num_folds": schema.get("num_folds", 5),
                "split_file": "splits/fold_assignments.tsv",
            },
        }
    }

    if schema["group_column"]:
        task_dict["task"]["data_config"]["group_column"] = schema["group_column"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(task_dict, f, sort_keys=False)

    return task_dict


def generate_baseline_config(
    task_name: str,
    schema: Dict[str, Any],
    train_rel_path: str,
    output_path: Path,
) -> Path:
    """Generate a GroundingGate-compliant baseline experiment config."""
    is_text = schema["modality"] == "text"
    is_reg = schema["task_type"] == "regression"
    model_name = "tfidf_logistic_regression" if is_text else ("ridge" if is_reg else "logistic_regression")
    model_family = "linear"
    approach_type = "ml"

    exp_payload = {
        "experiment": {
            "id": "exp000_baseline",
            "branch": "baseline",
            "parent_id": "none",
            "problem_addressed": f"Establish official empirical benchmark for {task_name} using standard regularized baseline.",
            "hypothesis": f"A baseline {model_name} pipeline provides a verified lower bound for {schema['primary_metric']}.",
            "intervention": "Default regularized linear baseline with stratified/grouped cross-validation.",
            "description": f"Automated baseline for {task_name}",
        },
        "task": {
            "name": task_name,
            "type": schema["task_type"],
            "primary_metric": schema["primary_metric"],
            "direction": schema["direction"],
            "approach_type": approach_type,
            "model_family": model_family,
        },
        "grounding": {
            "source_type": "verified_baseline",
            "source_id": "canonical_linear_baseline",
            "retrieval_summary": f"Canonical regularized baseline for {schema['modality']} modeling.",
            "verified_via": "local_registry",
        },
        "assumption_register": {
            "known_facts": [
                "Data splits adhere to validation assignments in splits/fold_assignments.tsv.",
            ],
            "assumptions": [
                "Features are linearly or logistically separable with L2 regularization.",
            ],
            "uncertainty_level": "low",
            "verification_probe": "ai-harness-agent act --action run_smoke_test --config-path configs/exp000_baseline.yaml",
        },
        "constraints": {
            "max_params_limit": 150000000,
        },
        "data": {
            "train_path": train_rel_path,
            "folds": list(range(schema.get("num_folds", 5))),
        },
        "model": {
            "name": "baseline",
            "params": {"C": 1.0} if not is_reg else {"alpha": 1.0},
        },
        "training": {
            "seed": 42,
            "debug": False,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(exp_payload, f, sort_keys=False)
    return output_path


def generate_validation_splits(
    df: pd.DataFrame,
    id_col: str,
    target_col: str,
    group_col: Optional[str],
    task_type: str,
    output_path: Path,
    num_folds: int = 5,
) -> Path:
    """Generate proposed K-fold assignments for review."""
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    df = df.copy().reset_index(drop=True)
    n_samples = len(df)
    folds = np.zeros(n_samples, dtype=int)

    if n_samples < 2:
        splits_df = pd.DataFrame({id_col: df[id_col], "fold": 0})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        splits_df.to_csv(output_path, sep="\t", index=False)
        return output_path

    if group_col and group_col in df.columns:
        n_groups = df[group_col].nunique()
        actual_folds = min(num_folds, n_groups)
        if actual_folds >= 2:
            gkf = GroupKFold(n_splits=actual_folds)
            groups = df[group_col].fillna("unknown").astype(str)
            for fold, (_, val_idx) in enumerate(gkf.split(df, groups=groups)):
                folds[val_idx] = fold
    elif task_type in ("binary_classification", "multiclass_classification"):
        y = df[target_col].fillna("missing").astype(str)
        min_class_count = int(y.value_counts().min()) if len(y.value_counts()) > 0 else 0
        actual_folds = min(num_folds, min_class_count)
        if actual_folds >= 2:
            skf = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)
            for fold, (_, val_idx) in enumerate(skf.split(df, y=y)):
                folds[val_idx] = fold
        else:
            actual_folds = min(num_folds, n_samples)
            if actual_folds >= 2:
                kf = KFold(n_splits=actual_folds, shuffle=True, random_state=42)
                for fold, (_, val_idx) in enumerate(kf.split(df)):
                    folds[val_idx] = fold
    else:
        actual_folds = min(num_folds, n_samples)
        if actual_folds >= 2:
            kf = KFold(n_splits=actual_folds, shuffle=True, random_state=42)
            for fold, (_, val_idx) in enumerate(kf.split(df)):
                folds[val_idx] = fold

    splits_df = pd.DataFrame({
        id_col: df[id_col],
        "fold": folds,
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(output_path, sep="\t", index=False)
    return output_path


def _columns(path):
    """Read headers only where the table format supports it."""
    if path is None:
        return None
    if path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        return list(pd.read_csv(path, sep=sep, nrows=0).columns)
    if path.suffix.lower() in {".parquet", ".pq"}:
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).schema_arrow.names
    return list(load_dataframe_file(path).columns)


def bootstrap_competition_task(
    dataset_dir: Path | str = "dataset",
    context_file: Path | str = "docs/TASK.md",
    output_config: Path | str = "configs/task.yaml",
    project_root: Optional[Path | str] = None,
    *,
    preview: bool = False,
) -> Dict[str, Any]:
    """Prepare managed files in isolation. Never reinitialize an existing workspace."""
    root = Path(project_root or ".").expanduser().resolve()
    if is_framework(root):
        raise ValueError("Select the competition directory, not the framework checkout.")
    data_dir = workspace_path(root, dataset_dir)
    ctx_path = workspace_path(root, context_file)
    config = workspace_path(root, output_config).relative_to(root)
    if config.suffix.lower() not in {".yaml", ".yml"} or any(part.startswith(".") for part in config.parts):
        raise ValueError("Use a workspace YAML path for --output.")
    baseline = config.parent / "exp000_baseline.yaml"
    splits = Path("splits/fold_assignments.tsv")
    if config == baseline or config == Path("prompts/ai-harness/phase-pack.yaml"):
        raise ValueError("The task and baseline paths must differ.")
    required = (config, baseline, splits, MANIFEST_RELATIVE_PATH)
    existing = [path.as_posix() for path in required if workspace_path(root, path).exists()]
    if existing:
        raise FileExistsError("Preserving existing files: " + ", ".join(existing)
                              + ". Run ai-harness onboard to inspect the workspace before integrating.")
    if not data_dir.is_dir():
        raise FileNotFoundError("Select an extracted dataset directory with --dataset.")
    if not ctx_path.is_file():
        raise FileNotFoundError(f"Create {context_file} with **Primary Metric** and **Target Column** "
                                "from the competition rules. --context expects a local file.")
    data_files = find_data_files(data_dir)
    train_file = data_files["train"]
    if not train_file:
        raise FileNotFoundError("No training table found. Extract archives into a new directory first.")
    context = extract_context_from_markdown(ctx_path)
    task_name = context.get("name") or train_file.stem.capitalize()
    platform = context.get("platform") or "unspecified"
    df = load_dataframe_file(train_file)
    test_columns = _columns(data_files["test"])
    schema = analyze_dataset_schema(
        df, context, test_columns=test_columns, submission_columns=_columns(data_files["sample_submission"]),
    )
    features = [c for c in df if c not in {schema["target_column"], schema["id_column"], schema["group_column"]}]
    if not features or (test_columns is not None and set(features) - set(test_columns)):
        raise ValueError("Review feature columns. Training features must be present in test.")
    schema["feature_columns"] = features
    other_paths = {f"{role}_path": file.relative_to(root).as_posix()
                   for role, file in data_files.items() if file and role != "train"}
    schema["other_paths"] = other_paths
    train_rel = train_file.relative_to(root).as_posix()
    with tempfile.TemporaryDirectory(prefix="harness-draft-") as tmp:
        stage = Path(tmp).resolve()
        generate_task_yaml(task_name, platform, schema, train_rel, stage / config)
        generate_baseline_config(task_name, schema, train_rel, stage / baseline)
        generate_validation_splits(df, schema["id_column"], schema["target_column"],
                                   schema["group_column"], schema["task_type"], stage / splits,
                                   schema["num_folds"])
        changes = stage_attachment(root, stage, config, required=required, preview=preview)

    return {
        "status": "DRAFT" if preview else "SUCCESS",
        "review_required": True,
        "next_action": ("Review the proposed columns, metric and splits. To apply, run ai-harness-bootstrap "
                        "with the same --project-root, --context, --dataset and --output."
                        if preview else "Run ai-harness validate-task and ai-harness-agent context. "
                        "Confirm task and data before accepting a baseline."),
        "task_name": task_name, "platform": platform,
        **{key: schema[key] for key in ("modality", "task_type", "primary_metric", "direction",
                                       "id_column", "target_column", "group_column", "num_folds")},
        "sources": {
            "target_column": schema["target_source"], "primary_metric": ctx_path.relative_to(root).as_posix(),
            **{key: "task description" if key in context else source for key, source in (
                ("id_column", "unique ID candidate"), ("direction", "metric registry"),
                ("group_column", "column names"), ("modality", "training feature types"),
                ("task_type", "training labels and metric"),
            )},
            "split": "proposed grouped folds" if schema["group_column"] else "proposed shuffled folds",
        },
        "samples_count": len(df), "train_file": train_rel, **other_paths,
        "splits_file": splits.as_posix(), "config_file": config.as_posix(),
        "baseline_config": baseline.as_posix(), "skill_file": ".agents/skills/harness/SKILL.md",
        "project_file": MANIFEST_RELATIVE_PATH.as_posix(),
        **changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap task onboarding and data ingestion for AI-Harness")
    parser.add_argument("--project-root", type=str, default=None, help="Competition workspace root")
    parser.add_argument("--dataset", type=str, default="dataset", help="Directory containing dataset files or archives")
    parser.add_argument("--context", type=str, default="docs/TASK.md", help="Markdown context document describing task")
    parser.add_argument("--output", type=str, default="configs/task.yaml", help="Destination path for generated task.yaml")
    args = parser.parse_args()

    try:
        from harness.toolchain import ensure_pinned_toolchain

        _pinned = ensure_pinned_toolchain(args.project_root, "tools.bootstrap_task", sys.argv[1:])
        if _pinned is not None:
            sys.exit(int(_pinned.returncode))
        project_root = Path(args.project_root).expanduser().resolve() if args.project_root else Path.cwd().resolve()
        report = bootstrap_competition_task(
            dataset_dir=args.dataset,
            context_file=args.context,
            output_config=args.output,
            project_root=project_root,
        )
        print(json.dumps(report, indent=2))
    except Exception as e:
        print(json.dumps({"status": "REVIEW_REQUIRED", "reason": str(e)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
