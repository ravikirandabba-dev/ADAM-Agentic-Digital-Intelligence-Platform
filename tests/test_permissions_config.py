"""
Public GitHub Configuration & Fresh-Install Permissions Initialization Tests.
All filesystem writes use isolated tmp_path fixtures; the user's real local
permissions.json is never modified or deleted.
"""

import json
from pathlib import Path
from unittest.mock import patch

from adam import permissions as perms_mod
from adam.permissions import PermissionsManager, _expand_directory_entry

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_permissions_example_json_is_portable_and_safe():
    example_path = REPO_ROOT / "permissions.example.json"
    assert example_path.exists()
    raw = example_path.read_text(encoding="utf-8")

    # Must not leak personal usernames or machine-specific hardcoded paths
    assert "dravi" not in raw.lower()
    assert "c:\\users\\" not in raw.lower()
    assert "c:/users/" not in raw.lower()
    assert "c:\\adam" not in raw.lower()
    assert "c:/adam" not in raw.lower()

    data = json.loads(raw)
    grants = data["grants"]
    assert grants["workstation_control"] is False
    assert "%PROJECT_DIR%" in grants["allowed_directories"]
    assert any("%USERPROFILE%" in d for d in grants["allowed_directories"])

    safety = data["safety_restrictions"]
    assert safety["pause_when_workstation_locked"] is True
    for req in ("permanent_deletion", "send_message", "send_email", "make_purchase", "share_private_files"):
        assert req in safety["require_confirmation"]

    # Non-local connectors must not claim to be connected in the public template
    for cid in ("google_calendar", "email", "notion"):
        assert data["connectors"][cid]["status"] == "pending_auth"
        assert data["connectors"][cid]["verified"] is False


def test_fresh_install_initializes_safe_local_permissions(tmp_path):
    target_file = tmp_path / "permissions.json"
    fake_docs = tmp_path / "Documents"
    fake_docs.mkdir()
    assert not target_file.exists()

    with patch.object(perms_mod, "PERMISSIONS_FILE", target_file), \
         patch.object(perms_mod, "get_default_directories", return_value=[str(fake_docs)]):
        PermissionsManager._data = None
        data = PermissionsManager.load()

    assert target_file.exists()
    saved = json.loads(target_file.read_text(encoding="utf-8"))
    assert data["grants"]["workstation_control"] is False
    assert saved["grants"]["workstation_control"] is False
    assert saved["grants"]["allowed_directories"] == [str(fake_docs)]
    assert saved["safety_restrictions"]["pause_when_workstation_locked"] is True


def test_corrupt_permissions_file_does_not_overwrite_user_file(tmp_path):
    target_file = tmp_path / "permissions.json"
    broken_content = "{invalid json!!!"
    target_file.write_text(broken_content, encoding="utf-8")

    with patch.object(perms_mod, "PERMISSIONS_FILE", target_file):
        PermissionsManager._data = None
        data = PermissionsManager.load()

    # Must fall back safely in memory while leaving user's file untouched
    assert target_file.read_text(encoding="utf-8") == broken_content
    assert data["grants"]["workstation_control"] is False
    assert data["safety_restrictions"]["pause_when_workstation_locked"] is True


def test_portable_placeholders_expand_safely(tmp_path):
    fake_root = tmp_path / "repo"
    fake_home = tmp_path / "home"
    (fake_root).mkdir()
    (fake_home / "Downloads").mkdir(parents=True)

    with patch.object(perms_mod, "PROJECT_ROOT", fake_root), \
         patch.dict("os.environ", {"USERPROFILE": str(fake_home)}):
        assert _expand_directory_entry("%PROJECT_DIR%") == fake_root
        assert _expand_directory_entry(r"%USERPROFILE%\Downloads") == fake_home / "Downloads"


def test_example_config_preserves_security_checks(tmp_path):
    example_data = json.loads((REPO_ROOT / "permissions.example.json").read_text(encoding="utf-8"))
    target_file = tmp_path / "permissions.json"
    target_file.write_text(json.dumps(example_data, indent=2), encoding="utf-8")

    with patch.object(perms_mod, "PERMISSIONS_FILE", target_file):
        PermissionsManager._data = None
        # Locked workstation blocks actions
        allowed, status, _ = PermissionsManager.check_grant("launch_apps", workstation_locked=True)
        assert allowed is False and status == "locked"
        # Sensitive confirmation gate enforced
        allowed2, status2, _ = PermissionsManager.check_grant("file_search", action_name="permanent_deletion", confirmed=False)
        assert allowed2 is False and status2 == "confirmation_required"
        # workstation_control denied by default
        allowed3, status3, _ = PermissionsManager.check_grant("workstation_control", confirmed=True)
        assert allowed3 is False and status3 == "denied"


def test_gitignore_excludes_local_permissions_and_allows_example():
    lines = [
        ln.strip()
        for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "permissions.json" in lines
    assert "!permissions.example.json" in lines
