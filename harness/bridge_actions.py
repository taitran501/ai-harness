"""Compatibility facade for the domain-specific action handler mixins."""

from harness.bridge.params import (
    normalize_action_params as normalize_action_params,
    parse_boolean as parse_boolean,
)
from harness.bridge.actions import (
    CandidatesActionsMixin,
    CloudActionsMixin,
    DataActionsMixin,
    EndgameActionsMixin,
    ExperimentsActionsMixin,
    ModelAssetsActionsMixin,
    ResearchActionsMixin,
    SubmissionsActionsMixin,
    WorkspaceActionsMixin,
)


class ActionHandlerMixin(
    ModelAssetsActionsMixin,
    ResearchActionsMixin,
    WorkspaceActionsMixin,
    DataActionsMixin,
    ExperimentsActionsMixin,
    CloudActionsMixin,
    CandidatesActionsMixin,
    SubmissionsActionsMixin,
    EndgameActionsMixin,
):
    """Aggregate the domain handlers on one bridge instance."""


__all__ = [
    "ActionHandlerMixin",
    "CandidatesActionsMixin",
    "CloudActionsMixin",
    "DataActionsMixin",
    "EndgameActionsMixin",
    "ExperimentsActionsMixin",
    "ModelAssetsActionsMixin",
    "ResearchActionsMixin",
    "SubmissionsActionsMixin",
    "WorkspaceActionsMixin",
    "normalize_action_params",
    "parse_boolean",
]
