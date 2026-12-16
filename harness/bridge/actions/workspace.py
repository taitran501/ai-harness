"""Workspace settings, task contract, experiment configuration, and bootstrap.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import time

import yaml

from harness.bridge.params import parse_boolean
from harness.bridge_common import ActionObservation
from harness.grounding_gate import GroundingGate


class WorkspaceActionsMixin:
    def _handle_update_workspace_settings(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        if params.get("gates"):
            raise ValueError("Gates require their verified actions")
        for key in ("mode", "manual_phase_override", "agent_context_config"):
            if key in params:
                if key == "agent_context_config":
                    # Persist only known AgentContextConfig fields; arbitrary
                    # agent-supplied keys would later crash priming render.
                    from harness.competition_state import AgentContextConfig

                    stored = dict(
                        self.comp_state.state.get("agent_context_config")
                        or {}
                    )
                    for field_name in AgentContextConfig.__dataclass_fields__:
                        if field_name in params[key]:
                            stored[field_name] = params[key][field_name]
                    self.comp_state.state[key] = stored
                else:
                    self.comp_state.state[key] = params[key]
        cid = params.get("toggle_pin_candidate")
        if cid:
            pinned = self.comp_state.state["candidate_pool"][
                "pinned_candidates"
            ]
            if cid in pinned:
                pinned.remove(cid)
            else:
                pinned.append(cid)
        self.comp_state.save()
        return ActionObservation(
            call.step_index, act, "SUCCESS", "Workspace settings updated"
        )

    def _handle_update_task_contract(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.io_utils import atomic_write_text
        from harness.task_spec import UniversalTaskSpec

        task_path = self.project.task_config_path
        existing_raw = task_path.read_text(encoding="utf-8") if task_path.is_file() else ""
        existing_doc = yaml.safe_load(existing_raw) or {}
        if not isinstance(existing_doc, dict) or not isinstance(existing_doc.get("task", existing_doc), dict):
            raise ValueError("Task YAML must contain a mapping")
        has_task_wrapper = isinstance(existing_doc, dict) and "task" in existing_doc
        task_dict = existing_doc.get("task", existing_doc) if isinstance(existing_doc, dict) else {}

        if "task" in params and params["task"]:
            document = params["task"]
        else:
            exec_patch = dict(params.get("execution") or {})
            if "backend" in params and params["backend"]:
                exec_patch["backend"] = params["backend"]
            if "locked" in params and params["locked"] is not None:
                exec_patch["locked"] = parse_boolean(params["locked"])
            if "locked" in exec_patch:
                exec_patch["locked"] = parse_boolean(exec_patch["locked"])
            task_dict.setdefault("execution", {}).update(exec_patch)
            document = task_dict

        UniversalTaskSpec.from_dict({"task": document})
        if has_task_wrapper:
            existing_doc["task"] = document
            write_doc = existing_doc
        else:
            write_doc = document
        atomic_write_text(
            task_path,
            yaml.safe_dump(write_doc, sort_keys=False, allow_unicode=True),
        )
        self._refresh_task_context()
        return ActionObservation(
            call.step_index,
            act,
            "SUCCESS",
            "Task contract updated; evidence will be rechecked",
        )

    def _handle_write_experiment_config(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.io_utils import atomic_write_text

        path = (self.project_root / params["path"]).resolve()
        path.relative_to(self.project_root / "configs")
        if path == self.project.task_config_path:
            raise ValueError("Use update_task_contract")
        cfg = yaml.safe_load(params["content"])
        GroundingGate.verify_config(
            cfg, config_path=str(path), raise_on_error=True
        )
        exp = cfg.get("experiment", {}).get("id", path.stem)
        cfg.setdefault("experiment", {})["id"] = exp
        if params.get("insight_id"):
            cfg.setdefault("research", {})["insight_id"] = params["insight_id"]
        if (self.artifacts_dir / exp / "artifact_manifest.json").is_file():
            raise ValueError(
                "Use a new experiment ID to change a run configuration"
            )
        from harness.state_store import workspace_lock

        with workspace_lock(self.artifacts_dir):
            review = self._review_research_config(cfg, params)
            if review["revisit_reason"]:
                cfg.setdefault("research", {})["revisit_reason"] = review["revisit_reason"]
            atomic_write_text(path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
            self._research_memory().propose(cfg, review["revisit_reason"], session.session_id)
        return ActionObservation(
            call.step_index,
            act,
            "SUCCESS",
            "Experiment config saved",
            artifact_path=str(path),
            data={"novelty_review": review},
        )

    def _handle_confirm_task_spec(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        self.comp_state.state["gates"]["spec_confirmed"] = True
        self.comp_state._append_audit_event(
            "TASK_SPEC_CONFIRMED",
            "A user approved the attached task specification.",
            {"task_config": str(self.project.task_config_path)},
        )
        self.comp_state.save()
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary="Task contract marked reviewed and confirmed.",
            artifact_path=str(
                self.project.task_config_path.relative_to(self.project_root)
            ).replace("\\", "/"),
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_bootstrap_task(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from tools.bootstrap_task import bootstrap_competition_task

        dataset_dir = params.get("dataset_dir", "dataset")
        context_file = params.get("context_file", "docs/TASK.md")
        output_config = params.get("output_config", "configs/task.yaml")
        proj_root = params.get("project_root") or self.project_root
        res = bootstrap_competition_task(
            dataset_dir=dataset_dir,
            context_file=context_file,
            output_config=output_config,
            project_root=proj_root,
        )
        # This action can initialize a different project. Keep the caller's approvals.
        from pathlib import Path

        if Path(proj_root).resolve() == self.project_root:
            self._refresh_task_context()
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Bootstrapped task '{res.get('task_name')}' ({res.get('modality')}, {res.get('task_type')}) with {res.get('samples_count')} samples.",
            data=res,
            artifact_path=res.get("config_file"),
            elapsed_seconds=round(time.time() - t0, 3),
        )
