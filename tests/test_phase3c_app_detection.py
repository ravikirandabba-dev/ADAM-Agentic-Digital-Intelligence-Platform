"""
Phase 3C.2 Regression Tests: Universal Windows App Detection Fix.
All Windows Registry (winreg) lookups, filesystem candidates, and permission/lock
checks are mocked/isolated with tmp_path. Zero applications are launched.
"""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from adam.tools import (
    APP_MAP,
    DesktopTools,
    _lookup_windows_app_path,
    _validate_exe_candidate,
    resolve_allowed_executable,
)


class _FakeRegKey:
    """Context manager matching winreg.OpenKey handle closing."""

    def __init__(self, value: str):
        self.value = value
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False


def _make_fake_winreg(entries: dict):
    """
    Creates a fake winreg module mapping (root, view, subkey_lower) -> default value.
    Tracks opened keys so tests can assert handles are reliably closed.
    """
    opened_keys = []

    fake = types.SimpleNamespace(
        HKEY_CURRENT_USER=1,
        HKEY_LOCAL_MACHINE=2,
        KEY_READ=0x20019,
        KEY_WOW64_64KEY=0x0100,
        KEY_WOW64_32KEY=0x0200,
        opened_keys=opened_keys,
    )

    def open_key(root, subkey, reserved=0, access=0):
        view = access & (fake.KEY_WOW64_64KEY | fake.KEY_WOW64_32KEY)
        key_tuple = (root, view, subkey.lower())
        if key_tuple not in entries:
            raise FileNotFoundError(f"Missing registry key: {subkey}")
        rk = _FakeRegKey(entries[key_tuple])
        opened_keys.append(rk)
        return rk

    def query_value_ex(key_obj, name):
        if name != "":
            raise FileNotFoundError(name)
        return key_obj.value, 1

    fake.OpenKey = open_key
    fake.QueryValueEx = query_value_ex
    return fake


def _empty_env(tmp_path: Path) -> dict:
    empty = str(tmp_path / "empty_dir")
    return {
        "SystemRoot": empty,
        "LOCALAPPDATA": empty,
        "ProgramFiles": empty,
        "ProgramFiles(x86)": empty,
    }


# -----------------------------------------------------------------------------
# 1. Registry App Paths detection (Chrome, Edge, env-var expansion, quotes)
# -----------------------------------------------------------------------------

def test_chrome_detected_via_hklm_64bit_app_paths(tmp_path):
    chrome_exe = tmp_path / "Chrome" / "Application" / "chrome.exe"
    chrome_exe.parent.mkdir(parents=True)
    chrome_exe.write_bytes(b"MZ")

    fake_reg = _make_fake_winreg({
        (2, 0x0100, r"software\microsoft\windows\currentversion\app paths\chrome.exe"): str(chrome_exe),
    })

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", return_value=None), \
         patch.dict("adam.tools.os.environ", _empty_env(tmp_path)):
        display, resolved, err = resolve_allowed_executable("Google Chrome")

    assert err is None
    assert display == "Google Chrome"
    assert Path(resolved) == chrome_exe.resolve()
    assert fake_reg.opened_keys and all(k.closed for k in fake_reg.opened_keys)


def test_edge_detected_via_app_paths(tmp_path):
    edge_exe = tmp_path / "Edge" / "Application" / "msedge.exe"
    edge_exe.parent.mkdir(parents=True)
    edge_exe.write_bytes(b"MZ")

    fake_reg = _make_fake_winreg({
        (2, 0x0200, r"software\microsoft\windows\currentversion\app paths\msedge.exe"): str(edge_exe),
    })

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", return_value=None), \
         patch.dict("adam.tools.os.environ", _empty_env(tmp_path)):
        display, resolved, err = resolve_allowed_executable("edge")

    assert err is None
    assert display == "Microsoft Edge"
    assert Path(resolved) == edge_exe.resolve()
    assert fake_reg.opened_keys and all(k.closed for k in fake_reg.opened_keys)


def test_registry_value_expands_systemroot_and_strips_quotes(tmp_path):
    sys_root = tmp_path / "FakeWindows"
    ps_exe = sys_root / "System32" / "WindowsPowerShell" / "v1.0" / "PowerShell.exe"
    ps_exe.parent.mkdir(parents=True)
    ps_exe.write_bytes(b"MZ")

    fake_reg = _make_fake_winreg({
        (2, 0x0100, r"software\microsoft\windows\currentversion\app paths\powershell.exe"): (
            '"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\PowerShell.exe"'
        ),
    })

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch.dict("adam.tools.os.environ", {"SystemRoot": str(sys_root)}):
        found = _lookup_windows_app_path("powershell.exe")

    assert found is not None
    assert Path(found) == ps_exe.resolve()
    assert all(k.closed for k in fake_reg.opened_keys)


def test_lookup_windows_app_path_handles_missing_winreg_gracefully():
    with patch.dict(sys.modules, {"winreg": None}):
        assert _lookup_windows_app_path("chrome.exe") is None


# -----------------------------------------------------------------------------
# 2. Safe installation-directory fallbacks & existing apps/aliases
# -----------------------------------------------------------------------------

def test_chrome_detected_via_program_files_fallback_when_registry_empty(tmp_path):
    prog_files = tmp_path / "Program Files"
    chrome_exe = prog_files / "Google" / "Chrome" / "Application" / "chrome.exe"
    chrome_exe.parent.mkdir(parents=True)
    chrome_exe.write_bytes(b"MZ")

    fake_reg = _make_fake_winreg({})
    env = _empty_env(tmp_path)
    env["ProgramFiles"] = str(prog_files)

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", return_value=None), \
         patch.dict("adam.tools.os.environ", env):
        display, resolved, err = resolve_allowed_executable("chrome")

    assert err is None
    assert display == "Google Chrome"
    assert Path(resolved) == chrome_exe.resolve()


def test_edge_detected_via_program_files_x86_fallback(tmp_path):
    prog_files_x86 = tmp_path / "Program Files (x86)"
    edge_exe = prog_files_x86 / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge_exe.parent.mkdir(parents=True)
    edge_exe.write_bytes(b"MZ")

    fake_reg = _make_fake_winreg({})
    env = _empty_env(tmp_path)
    env["ProgramFiles(x86)"] = str(prog_files_x86)

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", return_value=None), \
         patch.dict("adam.tools.os.environ", env):
        display, resolved, err = resolve_allowed_executable("Microsoft Edge")

    assert err is None
    assert display == "Microsoft Edge"
    assert Path(resolved) == edge_exe.resolve()


def test_notepad_continues_working(tmp_path):
    notepad_exe = tmp_path / "notepad.exe"
    notepad_exe.write_bytes(b"MZ")

    with patch("adam.tools.shutil.which", return_value=str(notepad_exe)):
        display, resolved, err = resolve_allowed_executable("notepad")

    assert err is None
    assert display == "Notepad"
    assert Path(resolved) == notepad_exe.resolve()


def test_vscode_special_case_and_alias_work_case_insensitively(tmp_path):
    assert APP_MAP["vscode"] == "Code.exe"

    fake_install = tmp_path / "Microsoft VS Code"
    fake_bin = fake_install / "bin"
    fake_bin.mkdir(parents=True)
    fake_exe = fake_install / "Code.exe"
    fake_exe.write_bytes(b"MZ")
    fake_cmd = fake_bin / "code.cmd"
    fake_cmd.write_text("@echo off", encoding="utf-8")

    fake_reg = _make_fake_winreg({})

    def _fake_which(name: str):
        return str(fake_cmd) if name == "code.cmd" else None

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", side_effect=_fake_which), \
         patch.dict("adam.tools.os.environ", _empty_env(tmp_path)):
        d1, r1, e1 = resolve_allowed_executable("vs code")
        d2, r2, e2 = resolve_allowed_executable("VSCode")

    assert e1 is None and d1 == "VS Code" and Path(r1) == fake_exe.resolve()
    assert e2 is None and d2 == "VS Code" and Path(r2) == fake_exe.resolve()


def test_windows_terminal_alias_works_case_insensitively(tmp_path):
    assert APP_MAP["windows terminal"] == "wt.exe"

    local_app = tmp_path / "LocalAppData"
    wt_exe = local_app / "Microsoft" / "WindowsApps" / "wt.exe"
    wt_exe.parent.mkdir(parents=True)
    wt_exe.write_bytes(b"MZ")

    fake_reg = _make_fake_winreg({})
    env = _empty_env(tmp_path)
    env["LOCALAPPDATA"] = str(local_app)

    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", return_value=None), \
         patch.dict("adam.tools.os.environ", env):
        display, resolved, err = resolve_allowed_executable("Windows Terminal")

    assert err is None
    assert display == "Terminal"
    assert Path(resolved) == wt_exe.resolve()


# -----------------------------------------------------------------------------
# 3. Validation, rejection, and security boundary tests
# -----------------------------------------------------------------------------

def test_missing_executable_rejected(tmp_path):
    missing = tmp_path / "missing.exe"
    assert _validate_exe_candidate(str(missing)) is None

    fake_reg = _make_fake_winreg({
        (2, 0x0100, r"software\microsoft\windows\currentversion\app paths\chrome.exe"): str(missing),
    })
    with patch.dict(sys.modules, {"winreg": fake_reg}):
        assert _lookup_windows_app_path("chrome.exe") is None


@pytest.mark.parametrize("ext", [".bat", ".cmd", ".ps1", ".vbs"])
def test_non_exe_scripts_rejected_by_validator_and_registry(tmp_path, ext):
    bad_script = tmp_path / f"chrome{ext}"
    bad_script.write_text("echo bad", encoding="utf-8")

    assert _validate_exe_candidate(str(bad_script)) is None

    fake_reg = _make_fake_winreg({
        (1, 0x0100, r"software\microsoft\windows\currentversion\app paths\chrome.exe"): str(bad_script),
    })
    with patch.dict(sys.modules, {"winreg": fake_reg}):
        assert _lookup_windows_app_path("chrome.exe") is None


def test_directory_path_rejected(tmp_path):
    fake_dir = tmp_path / "chrome.exe"
    fake_dir.mkdir()
    assert _validate_exe_candidate(str(fake_dir)) is None


def test_missing_allowlisted_app_returns_truthful_not_installed_message(tmp_path):
    fake_reg = _make_fake_winreg({})
    with patch.dict(sys.modules, {"winreg": fake_reg}), \
         patch("adam.tools.shutil.which", return_value=None), \
         patch.dict("adam.tools.os.environ", _empty_env(tmp_path)), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        display, resolved, err = resolve_allowed_executable("chrome")
        ok, msg = DesktopTools.launch_app("chrome")

    assert display == "Google Chrome"
    assert resolved is None
    assert err == "I couldn't find Google Chrome installed on this laptop, sir."
    assert ok is False
    assert msg == err
    mock_popen.assert_not_called()


def test_non_allowlisted_apps_and_command_injection_remain_blocked():
    for bad_input in [
        "malware_app",
        "chrome.exe & whoami",
        "chrome; calc",
        "../Windows/System32/cmd.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "chrome | dir",
    ]:
        display, resolved, err = resolve_allowed_executable(bad_input)
        assert resolved is None
        assert err is not None
        ok, _ = DesktopTools.launch_app(bad_input)
        assert ok is False


def test_permission_and_workstation_lock_checks_remain_enforced():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.check_grant", return_value=(False, "permission_denied", "Permission denied, sir.")), \
         patch("adam.tools.resolve_allowed_executable") as mock_resolve, \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("chrome")
        assert ok is False
        assert "denied" in msg.lower()
        mock_resolve.assert_not_called()
        mock_popen.assert_not_called()

    with patch("adam.tools.is_workstation_locked", return_value=True), \
         patch("adam.tools.PermissionsManager.pause_when_locked", return_value=True), \
         patch("adam.tools.resolve_allowed_executable") as mock_resolve, \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("chrome")
        assert ok is False
        assert "locked" in msg.lower()
        mock_resolve.assert_not_called()
        mock_popen.assert_not_called()
