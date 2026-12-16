"""Run a local tabular research trial with one agent-authored proposal per invocation.

Use python -m tools.live_research_trial from the framework checkout. The caller
chooses the next intervention after reviewing the previous sealed OOF result.
"""
from __future__ import annotations

import argparse
from io import StringIO
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold, train_test_split
import yaml

from harness.agent_bridge import AgentBridge
from harness.artifacts import frame_hash
from harness.decision_rules import load_registration, resolve_evidence, verified_comparison_evidence
from harness.intervention import changed_settings
from harness.macro_research import load_memory
from harness.project import attach_project
from harness.runner import main as run

SEED = 42
HORIZON = 3
EFFECT = 0.005
CONTROL = "exp000"
BASE_MODEL = {"name": "baseline", "params": {"transform": "passthrough", "class_weight": "balanced"}}


DATASETS = {"digits": load_digits, "iris": load_iris, "wine": load_wine}


def dataset_key(memory):
    for key in DATASETS:
        if memory.spec.name in {f"{key.title()} discovery", f"{key.title()} confirmation"}:
            return key
    raise ValueError("Unknown trial dataset")


def split_dataset(dataset="digits"):
    features, labels = DATASETS[dataset](return_X_y=True)
    frame = pd.DataFrame(features, columns=[f"x{i}" for i in range(features.shape[1])])
    frame["id"] = frame.index
    frame["label"] = labels
    train, dev = train_test_split(frame, test_size=0.2, random_state=SEED, stratify=labels)
    train = train.reset_index(drop=True)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    train["fold"] = -1
    for fold, (_, valid) in enumerate(cv.split(train, train.label)):
        train.loc[valid, "fold"] = fold
    return train, dev


def initialize(root, confirmation=False, *, dataset="digits"):
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "dataset").mkdir()
    train, dev = split_dataset(dataset)
    train.to_csv(root / "dataset/train.csv", index=False)
    data = {"train_path": "dataset/train.csv", "id_column": "id", "target_column": "label"}
    validation = {"strategy": "kfold", "num_folds": 3}
    if confirmation:
        dev.to_csv(root / "dataset/dev.csv", index=False)
        data["dev_path"] = "dataset/dev.csv"
        validation = {"strategy": "holdout", "partition": "confirmation", "dev_split_name": "dev"}
    metric = {"task_type": "multiclass_classification", "primary_metric": "macro_f1", "direction": "maximize"}
    task = {
        "name": dataset.title() + (" confirmation" if confirmation else " discovery"),
        "modality": "tabular", **metric, "data_config": data, "validation": validation,
        "inputs": [{"name": "features", "type": "tabular",
                    "source_columns": [col for col in train if col.startswith("x")]}],
        "subtasks": [{"id": "label", "column": "label", **metric, "classes": [str(i) for i in sorted(train.label.unique())]}],
        "submission_spec": {"audit_policy": {"max_comparisons": 1 if confirmation else HORIZON}},
    }
    task_path = root / "configs/task.yaml"
    task_path.write_text(yaml.safe_dump({"task": task}), encoding="utf-8")
    attach_project(root, task_path, install_global=False)
    return load_memory(root)


def reference(exp_id, partition):
    return {"kind": "full_run", "id": exp_id, "partition": partition}


def attempt_path(memory, exp_id):
    failures = [e for e in memory.entries() if e["kind"] == "execution"
                and e.get("exp_id") == exp_id and e.get("action") == "run_smoke_test"
                and e.get("outcome") == "FAILED"]
    suffix = f"-retry{len(failures)}" if failures else ""
    return memory.root / "configs" / f"{exp_id}{suffix}.yaml"


def execute(memory, experiment, model, links, partition):
    exp_id = experiment["id"]
    cfg = {
        "experiment": experiment, "model": model, "research": links,
        "data": {"input_variants": ["features"], "selection_variant": "features"},
        "validation": {"partition": partition}, "runtime": {"seed": SEED},
        "grounding": {"source_type": "verified_baseline", "source_id": "harness/models.py",
                      "verified_via": "local_registry",
                      "retrieval_summary": "Built-in estimator on the same numeric input columns."},
        "assumption_register": {
            "known_facts": ["The task declares numeric inputs and a multiclass label."],
            "assumptions": [experiment["hypothesis"]], "uncertainty_level": "medium",
            "verification_probe": "One local fold before the complete validation.",
        },
    }
    AgentBridge(memory.root)._review_research_config(cfg, {}, for_execution=True)
    path = attempt_path(memory, exp_id)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path.name}")
    memory.propose(cfg)
    with path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream)
    args = ["--project-root", str(memory.root), "--config", str(path), "--backend", "local"]
    try:
        if run(args + ["--debug", "--fold", "0"]):
            raise RuntimeError(f"Run failed for {exp_id}")
    except (Exception, SystemExit) as error:
        memory.record_execution("run_smoke_test", "FAILED",
                                f"{path.name} failed during smoke validation ({type(error).__name__}).",
                                exp_id=exp_id, insight_id=links.get("insight_id"))
        raise
    if run(args):
        raise RuntimeError(f"Run failed for {exp_id}")
    evidence = resolve_evidence(reference(exp_id, partition), project=memory.root, task_spec=memory.spec)
    truth = evidence["truth"].label.astype(int)
    pred = evidence["frame"].pred_label.astype(int)
    errors = pd.DataFrame({"actual": truth, "predicted": pred})[truth != pred]
    result = {"id": exp_id, "macro_f1": evidence["score"], "rows": len(truth), "errors": len(errors),
              "top_confusions": errors.value_counts().head(5).reset_index(name="count").to_dict("records")}
    return result


def baseline(memory, partition="oof"):
    experiment = {
        "id": CONTROL, "branch": "baseline", "parent_id": None,
        "problem_addressed": "Measure errors on the fixed validation partition.",
        "hypothesis": "A linear decision boundary on the original features provides a reproducible control.",
        "intervention": "Fit class-balanced logistic regression on unscaled numeric inputs.",
    }
    result = execute(memory, experiment, BASE_MODEL, {}, partition)
    memory.checkpoint(summary=json.dumps(result), next_action="Evaluate a registered change against exp000.")
    return result


def rule(partition, dataset="digits"):
    return {
        "schema_version": 1, "kind": "superiority",
        "metric": {"scope": "primary", "subtask_id": None, "name": "macro_f1"},
        "direction": "maximize", "control": reference(CONTROL, partition),
        "minimum_effect": {"value": EFFECT, "scale": "absolute"}, "comparator": "gte",
        "score_target": None,
        "evidence_requirements": {"partition": partition, "same_data": True, "same_splits": True,
                                  "same_scorer": True, "same_coverage": True},
        "uncertainty": {"method": "paired_bootstrap", "unit": "row", "unit_column": None,
                        "stratify_column": "label", "confidence_level": 0.95, "resamples": 10000, "seed": SEED},
        "multiplicity": {"family_id": dataset, "method": "bonferroni_fixed_horizon",
                         "max_comparisons": HORIZON if partition == "oof" else 1},
    }


def compare(memory, exp_id, proposal, partition="oof"):
    model = proposal["model"]
    if set(model) != {"name", "params"} or model["name"] not in {"baseline", "random_forest"}:
        raise ValueError("Use a built-in baseline or random_forest with explicit params")
    paths = [".".join(p) for p in changed_settings({"model": BASE_MODEL}, {"model": model})]
    if paths != [proposal["path"]]:
        raise ValueError(f"Declare a single model change. Observed {paths}")
    mechanism = proposal["mechanism"]
    action = proposal["intervention"]
    insight = memory.record_insight(
        title=action, observation=proposal["observation"], mechanism=mechanism, next_action=action,
        evidence=[CONTROL], family_id=proposal["family_id"], mechanism_id=proposal["mechanism_id"],
        source_refs=["harness/models.py"])
    plan = memory.plan_probe(
        insight_id=insight["id"], control=CONTROL, intervention=action,
        intervention_paths=[proposal["path"]], expected_observation=f"Gain at least {EFFECT} macro-F1.",
        alternative_explanation=proposal["alternative"], decision_rule=rule(partition, dataset_key(memory)),
        budget="One smoke probe and one validation", stop_rule="Stop after one paired comparison.")
    links = {"insight_id": insight["id"], "probe_plan_id": plan["id"], "decision_rule_id": plan["rule_id"]}
    if proposal.get("revisit_reason"):
        links["revisit_reason"] = proposal["revisit_reason"]
    experiment = {
        "id": exp_id, "branch": "feat", "parent_id": CONTROL,
        "problem_addressed": proposal["observation"],
        "hypothesis": f"{mechanism} Expected macro-F1 gain >= {EFFECT}.", "intervention": action,
    }
    result = execute(memory, experiment, model, links, partition)
    next_action = ("Inspect class errors before choosing the next mechanism."
                   if partition == "oof" else "Close the trial without further holdout comparisons.")
    decision = memory.record_decision(
        insight_id=insight["id"], rule_id=plan["rule_id"], candidate_evidence=reference(exp_id, partition),
        conclusion=f"{exp_id} achieved {result['macro_f1']:.6f} macro-F1 on {partition}.",
        lesson=f"Observed {result['errors']} errors over {result['rows']} predictions.",
        next_action=next_action, revisit_when="A new independent dataset becomes available.")
    receipt, _ = verified_comparison_evidence(memory.root, decision["evaluation_id"])
    if partition == "confirmation" and not receipt["independent_confirmation"]:
        raise ValueError("Expected a verified independent holdout")
    result.update({k: receipt[k] for k in ("control_score", "gain", "outcome", "reason_codes",
                                           "uncertainty", "evaluation_id", "independent_confirmation")})
    memory.checkpoint(summary=json.dumps(result), next_action=next_action, insight_ids=[insight["id"]])
    return result


def discovery(root):
    if (root / "selection.json").exists():
        raise ValueError("The trial is closed")
    if not (root / "configs/task.yaml").is_file():
        raise ValueError("Start a fresh discovery trial first")
    memory = load_memory(root)
    if memory.spec.name != f"{dataset_key(memory).title()} discovery":
        raise ValueError("Start a fresh discovery trial first")
    return memory


def retry_baseline(root):
    memory = discovery(root)
    if memory.sync() or attempt_path(memory, CONTROL).stem == CONTROL:
        raise ValueError("Expected a failed discovery baseline smoke test and no completed runs")
    return baseline(memory)


def propose(root, proposal):
    memory = discovery(root)
    count = len(memory.sync())
    if not 1 <= count <= HORIZON:
        raise ValueError("Expected a baseline and an unused comparison slot")
    exp_id = f"exp{count:03d}"
    return compare(memory, exp_id, proposal)


def select(receipts):
    """Only advance an effect that cleared both discovery checks."""
    expected = {f"exp{i:03d}" for i in range(1, HORIZON + 1)}
    if len(receipts) != HORIZON or {r["candidate"]["id"] for r in receipts} != expected:
        raise ValueError("Complete all three comparisons before selection")
    if any(r["control"] != reference(CONTROL, "oof") or r["candidate"]["partition"] != "oof"
           or r["checks"]["metric_gain"] not in {"pass", "fail"} for r in receipts):
        raise ValueError("Expected completed discovery comparisons against exp000")
    eligible = [r for r in receipts if r["reason_codes"] == ["CONFIRMATION_REQUIRED"]
                and r["checks"]["metric_gain"] == r["checks"]["uncertainty"] == "pass"]
    return min(eligible, key=lambda r: (-r["gain"], r["candidate"]["id"]), default=None)


def retrospective(root, review, insights, decisions, receipts):
    bridge = AgentBridge(root)
    _, coverage = bridge.execute_action("get_macro_hypothesis_map")
    if coverage.status != "SUCCESS":
        raise ValueError(coverage.summary)
    rejected = [{"insight_id": d["insight_id"], "decision_id": d["id"], "run_id": r["candidate"]["id"],
                 "mechanism_summary": insights[d["insight_id"]]["mechanism"],
                 "family_id": insights[d["insight_id"]]["family_id"]}
                for d, r in zip(decisions, receipts) if r["outcome"] == "rejected"]
    _, recorded = bridge.execute_action("record_macro_review", params={
        **review, "map_digest": coverage.data["map_digest"],
        "supported_mechanisms": [], "rejected_mechanisms": rejected})
    if recorded.status != "SUCCESS":
        raise ValueError(recorded.summary)


def confirm(root, review):
    memory = discovery(root)
    entries = memory.entries()
    decisions = [e for e in entries if e["kind"] == "decision"]
    insights = {e["id"]: e for e in entries if e["kind"] == "insight"}
    pairs = [verified_comparison_evidence(root, d["evaluation_id"]) for d in decisions]
    receipts = [r for r, _ in pairs]
    winner = select(receipts)
    # Recreating the split with a different dataset or library version could
    # expose discovery rows in the holdout. Check the entire original frame.
    dataset = dataset_key(memory)
    train, _ = split_dataset(dataset)
    train_hash = frame_hash(pd.read_csv(StringIO(train.to_csv(index=False))))
    for receipt, runs in pairs:
        control = runs["control"]
        if control["manifest"]["data_sha256"] != train_hash or control["cfg"]["model"] != BASE_MODEL:
            raise ValueError("The discovery data or control changed")
        if load_registration(root, receipt["rule_id"])["rule"] != rule("oof", dataset):
            raise ValueError("The discovery rule changed")
    retrospective(root, review, insights, decisions, receipts)
    selection = {"selected": winner["candidate"]["id"] if winner else None,
                 "evaluations": [r["evaluation_id"] for r in receipts]}
    with (root / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(selection, stream)
    if winner is None:
        return selection

    # The selected model comes from sealed discovery evidence, never the mutable proposal file.
    cfg = next(runs["candidate"]["cfg"] for r, runs in pairs if r == winner)
    registration = load_registration(root, winner["rule_id"])
    linked = insights[cfg["research"]["insight_id"]]
    proposal = {
        "model": cfg["model"], "path": registration["intervention_contract"]["paths"][0],
        "intervention": cfg["experiment"]["intervention"],
        "observation": f"Discovery {selection['selected']} gained {winner['gain']:.6f} on OOF.",
        "alternative": "Selecting from three adaptive comparisons may overstate the gain.",
        "revisit_reason": "Single independent confirmation of the locked OOF choice.",
        **{key: linked[key] for key in ("family_id", "mechanism_id", "mechanism")},
    }
    holdout = initialize(root / "confirmation", confirmation=True, dataset=dataset)
    baseline(holdout, "confirmation")
    selection["confirmation"] = compare(holdout, selection["selected"], proposal, "confirmation")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["start", "retry-baseline", "propose", "confirm"])
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="Only for start, defaults to digits")
    args = parser.parse_args()
    if args.dataset and args.action != "start":
        parser.error("Dataset is fixed at start")
    root = args.root.resolve()
    if args.action == "start":
        result = baseline(initialize(root, dataset=args.dataset or "digits"))
    elif args.action == "retry-baseline":
        result = retry_baseline(root)
    elif args.action == "confirm":
        if not args.review:
            parser.error("confirm requires --review")
        result = confirm(root, json.loads(args.review.read_text(encoding="utf-8")))
    else:
        if not args.proposal:
            parser.error("propose requires --proposal")
        result = propose(root, json.loads(args.proposal.read_text(encoding="utf-8")))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
