"""
Authentication & Credential Readiness Contract for Future ADAM Connectors.
Defines the interface for OAuth/token storage (without implementing external
account connectors in Phase 1). Never prints or logs secret values.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Any

from adam.permissions import PermissionsManager


class AuthStatus(str, Enum):
    NOT_REQUIRED = "not_required"
    PENDING_AUTH = "pending_auth"
    CONFIGURED = "configured"
    VERIFIED = "verified"
    EXPIRED = "expired"
    ERROR = "error"


class AuthProvider(ABC):
    """Base contract for future credentialed connectors (Google OAuth, Notion, IMAP)."""

    @property
    @abstractmethod
    def connector_id(self) -> str:
        pass

    @abstractmethod
    def get_status(self) -> AuthStatus:
        pass

    @abstractmethod
    def is_authenticated(self) -> bool:
        pass


def get_connector_auth_summary() -> Dict[str, Dict[str, Any]]:
    """
    Returns sanitized connector readiness metadata (never includes secrets or tokens).
    """
    connectors = PermissionsManager.get_connectors()
    summary: Dict[str, Dict[str, Any]] = {}
    for cid, info in connectors.items():
        status = str(info.get("status", "not_implemented"))
        verified = bool(info.get("verified", False))
        summary[cid] = {
            "name": info.get("name", cid),
            "status": status,
            "verified": verified,
            "description": info.get("description", ""),
            "ready_for_calls": status == "connected" and verified,
        }
    return summary
