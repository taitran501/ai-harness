"""Competition freeze, unfreeze, and finalization actions.

Handler bodies are preserved from the original ActionHandlerMixin. All
domain mixins share the same call signature and the final bridge instance.
"""

from __future__ import annotations

import time

from harness.bridge_common import ActionObservation


class EndgameActionsMixin:
    def _handle_freeze_candidate(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        s1 = params.get("slot_1_id")
        s2 = params.get("slot_2_id")
        if not s1:
            candidates = self.comp_state.state["candidate_pool"].get(
                "synthesized_candidates", []
            )
            if candidates:
                s1 = candidates[0].get("id")
                if len(candidates) > 1 and not s2:
                    s2 = candidates[1].get("id")
            else:
                raise ValueError(
                    "Parameter 'slot_1_id' is required for 'freeze_candidate' when candidate pool is empty."
                )
        lock = self.comp_state.freeze_final_candidates(
            slot_1_id=s1,
            slot_2_id=s2,
            notes=params.get(
                "notes", f"Frozen via AgentBridge session {session.session_id}"
            ),
        )
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Frozen final portfolio ({s1}, {s2}) into FROZEN_FINAL_LOCK.json.",
            artifact_path="submissions/FROZEN_FINAL_LOCK.json",
            data=lock,
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_emergency_unfreeze(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        reason = params.get("reason")
        if not reason:
            raise ValueError("Unfreeze requires an explicit reason")
        res = self.comp_state.emergency_unfreeze(reason=reason)
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Emergency unfreeze executed: {reason}",
            data=res,
            elapsed_seconds=round(time.time() - t0, 3),
        )

    def _handle_finalize_competition(
        self,
        call,
        session,
        journal,
        sub_mgr,
        act,
        params,
        t0,
    ) -> ActionObservation:
        res = self.comp_state.finalize_competition(params, journal, sub_mgr)
        session.status = "COMPLETED"
        session.stop_reason = "COMPETITION_FINALIZED"
        return ActionObservation(
            step_index=call.step_index,
            action=act,
            status="SUCCESS",
            summary=f"Generated Competition Closure & Reproducibility Report at '{res['report_path']}'.",
            artifact_path=res["report_path"],
            data=res,
            elapsed_seconds=round(time.time() - t0, 3),
        )
