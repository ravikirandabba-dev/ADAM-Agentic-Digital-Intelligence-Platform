"""
Persistent Permissions and Safety Control for ADAM.
Manages persistent grants for laptop control, allowed directory boundaries,
safety gates requiring confirmation, and connector status matrices.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PERMISSIONS_FILE = PROJECT_ROOT / "permissions.json"
PERMISSIONS_EXAMPLE_FILE = PROJECT_ROOT / "permissions.example.json"


def _expand_directory_entry(raw_dir: str) -> Path:
    """Expands portable placeholders (%PROJECT_DIR%, %ENV_VAR%, ~) into a local Path."""
    text = str(raw_dir or "").strip()
    text = text.replace("%PROJECT_DIR%", str(PROJECT_ROOT))
    text = os.path.expandvars(text)
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def get_default_directories() -> List[str]:
    """Auto-detects real user directories including OneDrive redirects and the project root."""
    home = Path.home()
    candidates = [
        home / "Documents",
        home / "OneDrive" / "Documents",
        home / "Desktop",
        home / "OneDrive" / "Desktop",
        home / "Downloads",
        PROJECT_ROOT,
    ]
    valid_paths = [str(p.resolve()) for p in candidates if p.exists()]
    return list(dict.fromkeys(valid_paths))  # preserve order & unique


DEFAULT_PERMISSIONS: Dict[str, Any] = {
    "version": "1.0",
    "grants": {
        "launch_apps": True,
        "volume_control": True,
        "file_search": True,
        "window_control": True,
        "clipboard_access": True,
        "media_control": True,
        "open_urls": True,
        "workstation_control": False,
        "allowed_directories": get_default_directories()
    },
    "safety_restrictions": {
        "require_confirmation": [
            "permanent_deletion",
            "send_message",
            "send_email",
            "make_purchase",
            "share_private_files"
        ],
        "pause_when_workstation_locked": True
    },
    "connectors": {
        "local_desktop": {
            "name": "Local Desktop Control",
            "status": "connected",
            "description": "Allowlisted app launching, volume adjustment, and safe directory file opening",
            "verified": True
        },
        "web_browser": {
            "name": "Web Browser",
            "status": "not_implemented",
            "description": "Default browser navigation and web content lookup (Planned — not yet implemented)",
            "verified": False
        },
        "google_calendar": {
            "name": "Google Calendar",
            "status": "pending_auth",
            "description": "Read schedule and manage events (Requires Google OAuth)",
            "verified": False
        },
        "email": {
            "name": "Email Integration",
            "status": "pending_auth",
            "description": "Inbox search and draft preparation (Requires IMAP/SMTP/OAuth)",
            "verified": False
        },
        "notion": {
            "name": "Notion Workspace",
            "status": "pending_auth",
            "description": "Search Notion pages and sync tasks (Requires Notion API token)",
            "verified": False
        }
    }
}

# Sensitive action patterns requiring explicit user confirmation.
# Uses targeted phrases with word boundaries to minimize false positives on benign questions.
_SENSITIVE_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"\bpermanently\s+delete\b", re.IGNORECASE),
    re.compile(r"\b(?:delete|erase|remove)\s+(?:the\s+|my\s+|this\s+|all\s+)?(?:files?|folders?|directories|documents?|emails?|messages?|data|events?)\b", re.IGNORECASE),
    re.compile(r"\b(?:format|wipe)\s+(?:the\s+|my\s+)?(?:drive|disk|pc|computer|laptop|files?)\b", re.IGNORECASE),
    re.compile(r"\b(?:send|compose\s+and\s+send)\s+(?:an?\s+|the\s+)?(?:email|mail|message|text|sms|whatsapp)\b", re.IGNORECASE),
    re.compile(r"\breply\s+to\s+(?:the\s+|that\s+)?(?:email|message|mail)\b", re.IGNORECASE),
    re.compile(r"\b(?:make\s+a\s+purchase|place\s+(?:an?\s+)?order|checkout|transfer\s+money|pay\s+for)\b", re.IGNORECASE),
    re.compile(r"\bbuy\s+(?:me\s+|a\s+|an\s+|the\s+|some\s+)\w+", re.IGNORECASE),
    re.compile(r"\b(?:share|upload|send)\s+(?:private|secret|confidential|sensitive)\s+(?:files?|data|keys?|credentials?|passwords?)\b", re.IGNORECASE),
)

# Tool-level sensitive categories requiring confirmation before execution
ALWAYS_CONFIRM_ACTIONS = frozenset({
    "permanent_deletion",
    "delete_file",
    "delete_event",
    "send_email",
    "send_message",
    "make_purchase",
    "share_private_files",
})


class PermissionsManager:
    _data: Dict[str, Any] = None

    @classmethod
    def _build_fresh_defaults(cls) -> Dict[str, Any]:
        """Builds a fresh local permissions config with auto-detected directories for this machine."""
        data = json.loads(json.dumps(DEFAULT_PERMISSIONS))
        data.setdefault("grants", {})["allowed_directories"] = get_default_directories()
        return data

    @classmethod
    def load(cls) -> Dict[str, Any]:
        """
        Loads permissions from permissions.json.
        - If missing (fresh install): initializes safely with auto-detected local directories.
        - If corrupt/unparseable: returns safe in-memory defaults WITHOUT overwriting the user's file.
        """
        if PERMISSIONS_FILE.exists():
            try:
                cls._data = json.loads(PERMISSIONS_FILE.read_text(encoding="utf-8"))
                return cls._data
            except Exception as e:
                print(f"[Permissions] Warning: Failed to parse permissions.json ({e}). Using safe in-memory defaults.")
                cls._data = cls._build_fresh_defaults()
                return cls._data

        cls._data = cls._build_fresh_defaults()
        cls.save()
        return cls._data

    @classmethod
    def save(cls):
        """Persists permissions to disk."""
        if cls._data is None:
            cls._data = cls._build_fresh_defaults()
        PERMISSIONS_FILE.write_text(json.dumps(cls._data, indent=2), encoding="utf-8")

    @classmethod
    def is_app_launch_allowed(cls) -> bool:
        data = cls.load()
        return bool(data.get("grants", {}).get("launch_apps", False))

    @classmethod
    def is_volume_control_allowed(cls) -> bool:
        data = cls.load()
        return bool(data.get("grants", {}).get("volume_control", False))

    @classmethod
    def is_file_search_allowed(cls) -> bool:
        data = cls.load()
        return bool(data.get("grants", {}).get("file_search", False))

    @classmethod
    def get_allowed_directories(cls) -> List[Path]:
        data = cls.load()
        raw_dirs = data.get("grants", {}).get("allowed_directories", [])
        resolved: List[Path] = []
        seen = set()
        for raw in raw_dirs:
            if not raw:
                continue
            p = _expand_directory_entry(raw)
            if p.exists():
                key = str(p.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    resolved.append(p)
        return resolved

    @classmethod
    def pause_when_locked(cls) -> bool:
        data = cls.load()
        return bool(data.get("safety_restrictions", {}).get("pause_when_workstation_locked", True))

    @classmethod
    def get_confirmation_categories(cls) -> List[str]:
        data = cls.load()
        return list(data.get("safety_restrictions", {}).get("require_confirmation", list(ALWAYS_CONFIRM_ACTIONS)))

    @classmethod
    def is_sensitive_action(cls, text: str) -> bool:
        """
        Determines if a command involves consequential actions that require explicit confirmation.
        """
        if not text:
            return False
        lower = text.strip().lower()
        return any(pattern.search(lower) for pattern in _SENSITIVE_PATTERNS)

    @classmethod
    def check_grant(
        cls,
        grant_name: str,
        *,
        action_name: str = "",
        requires_confirmation: bool = False,
        confirmed: bool = False,
        workstation_locked: bool = False,
    ) -> Tuple[bool, str, str]:
        """
        Centralized permission & safety check used by both regex fast path and tool registry.
        Returns (allowed, status_code, message).
        status_code in {'allowed', 'locked', 'denied', 'confirmation_required'}.
        """
        if workstation_locked and cls.pause_when_locked():
            return (False, "locked", "Your workstation's locked, sir. Pausing desktop actions.")

        act_lower = action_name.strip().lower()
        confirm_list = {c.lower() for c in cls.get_confirmation_categories()}
        if (requires_confirmation or act_lower in ALWAYS_CONFIRM_ACTIONS or act_lower in confirm_list) and not confirmed:
            return (
                False,
                "confirmation_required",
                "That action needs your explicit confirmation first, sir.",
            )

        if grant_name and grant_name != "none":
            data = cls.load()
            grants = data.get("grants", {})
            if not bool(grants.get(grant_name, False)):
                return (
                    False,
                    "denied",
                    f"Permission '{grant_name}' is currently disabled in permissions.json, sir.",
                )

        return (True, "allowed", "")

    @classmethod
    def get_connectors(cls) -> Dict[str, Any]:
        data = cls.load()
        return data.get("connectors", {})

    @classmethod
    def get_connector_status(cls, connector_id: str) -> str:
        connectors = cls.get_connectors()
        info = connectors.get(connector_id, {})
        return str(info.get("status", "not_implemented"))
