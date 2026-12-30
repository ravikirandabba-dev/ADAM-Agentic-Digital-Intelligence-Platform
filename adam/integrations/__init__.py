"""
Unified Tool & Integration Foundation for ADAM.
Provides ToolRegistry, ToolSpec, ToolResult, central permission enforcement,
and authentication readiness contracts.
"""

from adam.integrations.auth import AuthProvider, AuthStatus, get_connector_auth_summary
from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.permissions import authorize_tool
from adam.integrations.registry import ToolRegistry, build_default_registry
from adam.integrations.results import ToolResult, ToolStatus

__all__ = [
    "AuthProvider",
    "AuthStatus",
    "EmptyToolArgs",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "ToolStatus",
    "authorize_tool",
    "build_default_registry",
    "get_connector_auth_summary",
]
