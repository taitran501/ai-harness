"""EDA, data readiness, risk confirmation, and phase observations.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import time

from harness.bridge_common import ActionObservation


class DataActionsMixin:
    def _handle_run_eda(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.eda import run_eda

        result = run_eda(self.project_root, data_path=params.get("data_path"))
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"EDA profiled {len(result.get('reports', []))} dataset file(s) without copying raw rows.",
            artifact_path=result["paths"]["markdown"],
            data={
                "json_report": result["paths"]["json"],
                "reports": result.get("reports", []),
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_record_phase_output(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        from harness.phase_workflow import PhaseWorkflow

        phase_id = params.get("phase_id")
        response = params.get("response")
        response_file = params.get("response_file")
        if response is None and response_file:
            response_path = (self.project_root / response_file).resolve()
            response_path.relative_to(self.project_root)
            response = response_path.read_text(encoding="utf-8")
        if not isinstance(response, str):
            raise ValueError(
                "Provide `response` or a workspace-relative `response_file`."
            )
        workflow = PhaseWorkflow(
            self.project_root, self.project.task_config_path
        )
        record = workflow.record(
            str(phase_id or ""),
            response,
            sources=params.get("sources", []),
            artifacts=params.get("artifacts", []),
            metadata=params.get("metadata", {}),
        )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Recorded phase `{record['phase_id']}` response with {len(record['sources'])} source(s) and {len(record['artifacts'])} artifact(s).",
            artifact_path=record["response_path"],
            data=record,
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_inspect_data_readiness(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        report = self.comp_state.run_data_readiness_audit(params.get("config"))
        warns = [w.get("title", "") for w in report.get("warnings", [])]
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Executed {len(report.get('checks_performed', []))} declarative data checks; {len(warns)} warnings logged.",
            diagnostics_bottlenecks=warns,
            artifact_path=str(
                self.comp_state.data_report_file.relative_to(self.project_root)
            ).replace("\\", "/"),
            data={
                "checks_performed": report.get("checks_performed", []),
                "warnings": warns,
            },
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_confirm_data_risks(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        if not self.comp_state.state["gates"].get("spec_confirmed"):
            raise ValueError(
                "Review and confirm the task specification before confirming data risks."
            )
        report = self.comp_state.get_data_readiness_report(refresh=True)
        if report.get("status") == "BLOCKED":
            raise ValueError(
                "The latest data readiness report is BLOCKED; fix its critical checks first."
            )
        self.comp_state.state["gates"]["data_risks_confirmed"] = True
        self.comp_state._append_audit_event(
            "DATA_RISKS_CONFIRMED",
            "A user reviewed and confirmed the latest data readiness report.",
            {
                "report_status": report.get("status"),
                "report_path": str(self.comp_state.data_report_file),
            },
        )
        self.comp_state.save()
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Data readiness report ({report.get('status')}) reviewed and confirmed.",
            artifact_path=str(
                self.comp_state.data_report_file.relative_to(self.project_root)
            ).replace("\\", "/"),
            elapsed_seconds=round(time.time() - t0, 3),
        )
