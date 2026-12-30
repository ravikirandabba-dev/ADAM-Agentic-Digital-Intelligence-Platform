"""
Phase 3B Tests: Windows Desktop Control Tools, Permissions, Confirmation Gates,
Strict Schemas, Untrusted Clipboard Framing, URL Validation, and Failure Cases.
All tests are deterministic and mocked (no live OS side effects).
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from adam.integrations import build_default_registry
from adam.integrations.results import ToolStatus
from adam.permissions import DEFAULT_PERMISSIONS, PermissionsManager
from adam.tools import (
    DesktopTools,
    MediaControlArgs,
    OpenFolderArgs,
    OpenUrlArgs,
    WindowControlArgs,
    WriteClipboardArgs,
    dispatch_desktop_command,
)


def _mock_grants(**overrides):
    grants = dict(DEFAULT_PERMISSIONS["grants"])
    grants.update(overrides)
    data = json.loads(json.dumps(DEFAULT_PERMISSIONS))
    data["grants"] = grants
    return data


# -----------------------------------------------------------------------------
# 1. Registry registration, permission defaults, and strict extra='forbid'
# -----------------------------------------------------------------------------

def test_all_nine_phase3b_tools_registered_with_expected_permissions():
    reg = build_default_registry()
    expected = {
        "open_folder": ("file_search", False),
        "list_windows": ("window_control", False),
        "window_control": ("window_control", False),
        "read_clipboard": ("clipboard_access", False),
        "write_clipboard": ("clipboard_access", False),
        "get_battery_and_disk_status": ("none", False),
        "media_control": ("media_control", False),
        "lock_workstation": ("workstation_control", True),
        "open_url": ("open_urls", False),
    }
    for name, (grant, req_confirm) in expected.items():
        spec = reg.get(name)
        assert spec is not None, f"Missing tool {name}"
        assert spec.permission_grant == grant
        assert spec.requires_confirmation is req_confirm

    assert reg.get("read_clipboard").untrusted_output is True
    assert DEFAULT_PERMISSIONS["grants"]["window_control"] is True
    assert DEFAULT_PERMISSIONS["grants"]["clipboard_access"] is True
    assert DEFAULT_PERMISSIONS["grants"]["media_control"] is True
    assert DEFAULT_PERMISSIONS["grants"]["open_urls"] is True
    assert DEFAULT_PERMISSIONS["grants"]["workstation_control"] is False

    # Gemini & Ollama exports include all 9 new tools
    ollama_names = {t["function"]["name"] for t in reg.get_ollama_tools()}
    assert set(expected.keys()).issubset(ollama_names)


def test_phase3b_schemas_forbid_extra_keys_and_validate_enums():
    with pytest.raises(ValidationError):
        WindowControlArgs(target="Notepad", action="minimize", force=True)
    with pytest.raises(ValidationError):
        WindowControlArgs(target="Notepad", action="kill")
    with pytest.raises(ValidationError):
        WriteClipboardArgs(text="hi", format="html")
    with pytest.raises(ValidationError):
        WriteClipboardArgs(text="x" * 5000)
    with pytest.raises(ValidationError):
        OpenFolderArgs(folder="downloads", path="C:\\Windows")
    with pytest.raises(ValidationError):
        OpenFolderArgs(folder="all")
    with pytest.raises(ValidationError):
        MediaControlArgs(action="play_pause", repeat=2)
    with pytest.raises(ValidationError):
        MediaControlArgs(action="eject")
    with pytest.raises(ValidationError):
        OpenUrlArgs(url="https://example.com", new_tab=True)


# -----------------------------------------------------------------------------
# 2. Window listing & management (incl. WM_CLOSE confirmation gating)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_windows_and_permission_denied():
    reg = build_default_registry()

    def _enum(cb, _extra):
        cb(11, None)
        cb(22, None)

    titles = {11: "Notes - Notepad", 22: "Downloads"}
    classes = {11: "Notepad", 22: "CabinetWClass"}

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=True)), \
         patch("adam.tools.win32gui.GetForegroundWindow", return_value=11), \
         patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.IsWindowVisible", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", side_effect=lambda h: h == 22), \
         patch("adam.tools.win32gui.GetWindowText", side_effect=lambda h: titles[h]), \
         patch("adam.tools.win32gui.GetClassName", side_effect=lambda h: classes[h]), \
         patch("adam.tools.win32gui.EnumWindows", side_effect=_enum):
        res = await reg.execute("list_windows", {})
    assert res.status == ToolStatus.SUCCESS
    assert res.data["count"] == 2
    assert res.data["windows"][0]["focused"] is True
    assert res.data["windows"][1]["minimized"] is True

    # Denied when window_control=False
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=False)):
        denied = await reg.execute("list_windows", {})
    assert denied.status == ToolStatus.DENIED


@pytest.mark.asyncio
async def test_window_control_verify_actions_and_close_requires_confirmation():
    reg = build_default_registry()

    # Minimize verified
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=True)), \
         patch("adam.tools.find_window", return_value=101), \
         patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.GetWindowText", return_value="Notepad"), \
         patch("adam.tools.win32gui.ShowWindow") as mock_show, \
         patch("adam.tools.win32gui.IsIconic", return_value=True):
        res = await reg.execute("window_control", {"target": "notepad", "action": "minimize"})
    assert res.status == ToolStatus.SUCCESS
    mock_show.assert_called_once()

    # Maximize unverified -> honest failure
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=True)), \
         patch("adam.tools.find_window", return_value=101), \
         patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.GetWindowText", return_value="Notepad"), \
         patch("adam.tools.win32gui.ShowWindow"), \
         patch("adam.tools.ctypes.windll.user32.IsZoomed", return_value=0), \
         patch("adam.tools.time.sleep"):
        res_fail = await reg.execute("window_control", {"target": "notepad", "action": "maximize"})
    assert res_fail.status == ToolStatus.ERROR
    assert "couldn't verify" in res_fail.spoken_summary.lower()

    # Close MUST require confirmation when called via ToolRegistry
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=True)), \
         patch("adam.tools.win32gui.PostMessage") as mock_post:
        res_close = await reg.execute("window_control", {"target": "notepad", "action": "close"})
    assert res_close.status == ToolStatus.CONFIRMATION_REQUIRED
    mock_post.assert_not_called()

    # Close WITH explicit confirmed=True sends graceful WM_CLOSE and verifies window gone
    is_win_seq = iter([True, False])
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=True)), \
         patch("adam.tools.find_window", return_value=101), \
         patch("adam.tools.win32gui.IsWindow", side_effect=lambda _: next(is_win_seq, False)), \
         patch("adam.tools.win32gui.GetWindowText", return_value="Notepad"), \
         patch("adam.tools.win32gui.PostMessage") as mock_post:
        out = DesktopTools.window_control("notepad", "close", confirmed=True)
    assert out["success"] is True
    mock_post.assert_called_once()

    # Close gracefully when app stays open (unsaved changes) reports honest failure
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(window_control=True)), \
         patch("adam.tools.find_window", return_value=101), \
         patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.GetWindowText", return_value="Notepad"), \
         patch("adam.tools.win32gui.PostMessage"), \
         patch("adam.tools.time.sleep"):
        out_open = DesktopTools.window_control("notepad", "close", confirmed=True)
    assert out_open["success"] is False
    assert "still open" in out_open["spoken_summary"].lower()


# -----------------------------------------------------------------------------
# 3. Clipboard read/write (untrusted, size cap, verification, permission)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_clipboard_read_write_untrusted_size_cap_and_permissions():
    reg = build_default_registry()
    big_text = "A" * 5000

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(clipboard_access=True)), \
         patch("adam.tools.win32clipboard.OpenClipboard"), \
         patch("adam.tools.win32clipboard.CloseClipboard"), \
         patch("adam.tools.win32clipboard.IsClipboardFormatAvailable", return_value=True), \
         patch("adam.tools.win32clipboard.GetClipboardData", return_value=big_text):
        res = await reg.execute("read_clipboard", {})

    assert res.status == ToolStatus.SUCCESS
    assert res.untrusted is True
    assert res.data["truncated"] is True
    assert res.data["length"] == 4096
    payload = res.to_model_payload()
    assert "untrusted_external_data" in payload

    # Write verifies read-back match
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(clipboard_access=True)), \
         patch("adam.tools.win32clipboard.OpenClipboard"), \
         patch("adam.tools.win32clipboard.CloseClipboard"), \
         patch("adam.tools.win32clipboard.EmptyClipboard"), \
         patch("adam.tools.win32clipboard.SetClipboardData"), \
         patch("adam.tools.win32clipboard.GetClipboardData", return_value="hello sir"):
        wr_ok = await reg.execute("write_clipboard", {"text": "hello sir"})
    assert wr_ok.status == ToolStatus.SUCCESS
    assert wr_ok.data["verified"] is True

    # Write mismatch -> failure
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(clipboard_access=True)), \
         patch("adam.tools.win32clipboard.OpenClipboard"), \
         patch("adam.tools.win32clipboard.CloseClipboard"), \
         patch("adam.tools.win32clipboard.EmptyClipboard"), \
         patch("adam.tools.win32clipboard.SetClipboardData"), \
         patch("adam.tools.win32clipboard.GetClipboardData", return_value="wrong"):
        wr_bad = await reg.execute("write_clipboard", {"text": "hello sir"})
    assert wr_bad.status == ToolStatus.ERROR

    # Permission denied
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(clipboard_access=False)):
        denied = await reg.execute("read_clipboard", {})
    assert denied.status == ToolStatus.DENIED


# -----------------------------------------------------------------------------
# 4. Battery & disk status (incl. desktop without battery)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_battery_and_disk_status_with_and_without_battery():
    reg = build_default_registry()
    gib = 1024 ** 3
    fake_du = SimpleNamespace(total=100 * gib, used=60 * gib, free=40 * gib, percent=60.0)
    fake_batt = SimpleNamespace(percent=71, secsleft=3600, power_plugged=False)

    with patch("adam.tools.psutil.sensors_battery", return_value=fake_batt), \
         patch("adam.tools.psutil.disk_usage", return_value=fake_du):
        res = await reg.execute("get_battery_and_disk_status", {})
    assert res.status == ToolStatus.SUCCESS
    assert res.data["battery_percent"] == 71.0
    assert res.data["power_plugged"] is False
    assert res.data["disk_free_gb"] == 40.0
    assert "71%" in res.spoken_summary

    with patch("adam.tools.psutil.sensors_battery", return_value=None), \
         patch("adam.tools.psutil.disk_usage", return_value=fake_du):
        res_desk = await reg.execute("get_battery_and_disk_status", {})
    assert res_desk.status == ToolStatus.SUCCESS
    assert res_desk.data["battery_available"] is False


# -----------------------------------------------------------------------------
# 5. open_folder registered cleanly & fast path preserved
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_open_folder_registry_and_fast_path_coexist(tmp_path):
    reg = build_default_registry()
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(file_search=True)), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._list_explorer_hwnds", return_value=set()), \
         patch("adam.tools._wait_for_explorer_folder", return_value=(555, False)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen"):
        r_tool = await reg.execute("open_folder", {"folder": "downloads"})
        r_fast = dispatch_desktop_command("Open folder Downloads")

    assert r_tool.status == ToolStatus.SUCCESS
    assert r_fast == (True, "I've opened your Downloads folder, sir.")


# -----------------------------------------------------------------------------
# 6. Media control & workstation lock
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_media_control_and_lock_workstation_gates():
    reg = build_default_registry()

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(media_control=True)), \
         patch("adam.tools.ctypes.windll.user32.keybd_event") as mock_key:
        res = await reg.execute("media_control", {"action": "play_pause"})
    assert res.status == ToolStatus.SUCCESS
    assert mock_key.call_count == 2
    assert "sent the play/pause media key" in res.spoken_summary.lower()

    # Media denied
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(media_control=False)):
        res_denied = await reg.execute("media_control", {"action": "next"})
    assert res_denied.status == ToolStatus.DENIED

    # lock_workstation requires confirmation even if grant is enabled
    with patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(workstation_control=True)), \
         patch("adam.tools.ctypes.windll.user32.LockWorkStation") as mock_lock:
        res_conf = await reg.execute("lock_workstation", {})
    assert res_conf.status == ToolStatus.CONFIRMATION_REQUIRED
    mock_lock.assert_not_called()

    # Default grant (false) denies even when confirmed=True
    with patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(workstation_control=False)), \
         patch("adam.tools.ctypes.windll.user32.LockWorkStation") as mock_lock:
        res_lock_denied = DesktopTools.lock_workstation(confirmed=True)
    assert res_lock_denied["success"] is False
    assert res_lock_denied["status"] == "denied"
    mock_lock.assert_not_called()

    # Enabled + confirmed + verified lock succeeds
    with patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(workstation_control=True)), \
         patch("adam.tools.ctypes.windll.user32.LockWorkStation", return_value=1), \
         patch("adam.tools.is_workstation_locked", return_value=True):
        res_lock_ok = DesktopTools.lock_workstation(confirmed=True)
    assert res_lock_ok["success"] is True
    assert res_lock_ok["verified"] is True


# -----------------------------------------------------------------------------
# 7. URL opening validation (http/https only)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///C:/Windows/System32/cmd.exe",
        "javascript:alert(1)",
        "data:text/html,<h1>x</h1>",
        "ms-settings:privacy",
        "https://user:pass@example.com",
        "https://example.com/\nfoo",
        "https://",
    ],
)
async def test_open_url_rejects_unsafe_urls(bad_url: str):
    reg = build_default_registry()
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(open_urls=True)), \
         patch("adam.tools.webbrowser.open") as mock_browser:
        res = await reg.execute("open_url", {"url": bad_url})
    assert res.status == ToolStatus.ERROR
    mock_browser.assert_not_called()


@pytest.mark.asyncio
async def test_open_url_valid_https_and_permission_denied():
    reg = build_default_registry()
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(open_urls=True)), \
         patch("adam.tools.webbrowser.open", return_value=True) as mock_browser:
        res = await reg.execute("open_url", {"url": "https://example.com/docs"})
    assert res.status == ToolStatus.SUCCESS
    assert res.data["host"] == "example.com"
    mock_browser.assert_called_once_with("https://example.com/docs", new=2)

    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.load", return_value=_mock_grants(open_urls=False)):
        denied = await reg.execute("open_url", {"url": "https://example.com"})
    assert denied.status == ToolStatus.DENIED
