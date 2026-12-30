"""
Central Permission Adapter for ADAM's Unified Tool Registry.
Delegates directly to adam.permissions.PermissionsManager so all tool paths
(regex fast path, daemon LLM calls, and future connectors) share one source of truth.
"""

from typing import Tuple

from adam.integrations.results import ToolStatus
from adam.permissions import PermissionsManager
from adam.tools import is_workstation_locked


def authorize_tool(
    *,
    tool_name: str,
    permission_grant: str = "none",
    requires_confirmation: bool = False,
    confirmed: bool = False,
    respect_workstation_lock: bool = True,
) -> Tuple[bool, ToolStatus, str]:
    """
    Runs centralized lock, confirmation, and persistent-grant checks.
    Returns (allowed, ToolStatus, message).
    """
    locked = is_workstation_locked() if respect_workstation_lock else False
    allowed, code, msg = PermissionsManager.check_grant(
        permission_grant,
        action_name=tool_name,
        requires_confirmation=requires_confirmation,
        confirmed=confirmed,
        workstation_locked=locked,
    )
    if allowed:
        return True, ToolStatus.SUCCESS, ""
    if code == "locked":
        return False, ToolStatus.LOCKED, msg
    if code == "confirmation_required":
        return False, ToolStatus.CONFIRMATION_REQUIRED, msg
    return False, ToolStatus.DENIED, msg
