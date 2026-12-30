"""
Phase 3A Tests: Windows Control Reliability & Security Hardening.
Deterministic mocked tests verifying window matching, safe VS Code resolution,
fast-path regex routing separation, strict Pydantic extra='forbid', S_ISREG
validation, and fail-closed workstation-lock detection.
"""

import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from adam.integrations import build_default_registry
from adam.tools import (
    APP_MAP,
    DesktopTools,
    FindFileArgs,
    LaunchAppArgs,
    MuteAudioArgs,
    SetVolumeArgs,
    _matches_window,
    dispatch_desktop_command,
    is_workstation_locked,
    resolve_allowed_executable,
)


# -----------------------------------------------------------------------------
# 1. _matches_window() class/title matching
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "keyword,cls_name,title,expected",
    [
        ("explorer", "CabinetWClass", "Downloads", True),
        ("file explorer", "ExploreWClass", "Documents", True),
        ("explorer", "Notepad", "explorer_notes.txt - Notepad", False),
        ("chrome", "Chrome_WidgetWin_1", "OpenAI - Google Chrome", True),
        ("google chrome", "Chrome_WidgetWin_1", "Docs - Google Chrome", True),
        ("chrome", "Notepad", "chrome_notes.txt - Notepad", False),
        ("chrome", "Chrome_WidgetWin_1", "Microsoft Edge", False),
        ("edge", "Chrome_WidgetWin_1", "Home - Microsoft Edge", True),
        ("microsoft edge", "Chrome_WidgetWin_1", "Home - Microsoft Edge", True),
        ("edge", "Chrome_WidgetWin_1", "Edge Docs - Google Chrome", False),
        ("vs code", "Chrome_WidgetWin_1", "tools.py - Visual Studio Code", True),
        ("visual studio code", "Chrome_WidgetWin_1", "ADAM - Visual Studio Code", True),
        ("vs code", "Notepad", "vs code notes - Notepad", False),
        ("terminal", "CASCADIA_HOSTING_WINDOW_CLASS", "Windows PowerShell", True),
        ("powershell", "ConsoleWindowClass", "Windows PowerShell", True),
        ("powershell", "CASCADIA_HOSTING_WINDOW_CLASS", "PowerShell 7", True),
        ("powershell", "Notepad", "powershell.txt - Notepad", False),
        ("cmd", "ConsoleWindowClass", "Command Prompt", True),
        ("command prompt", "CASCADIA_HOSTING_WINDOW_CLASS", "C:\\Windows\\System32\\cmd.exe", True),
        ("cmd", "Notepad", "cmd notes - Notepad", False),
        ("notepad", "Notepad", "Untitled - Notepad", True),
        ("calculator", "ApplicationFrameWindow", "Calculator", True),
        ("paint", "MSPaintApp", "Untitled - Paint", True),
    ],
)
def test_matches_window_strict_classes_and_titles(keyword, cls_name, title, expected):
    with patch("adam.tools.win32gui.IsWindowVisible", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", return_value=False), \
         patch("adam.tools.win32gui.GetWindowText", return_value=title), \
         patch("adam.tools.win32gui.GetClassName", return_value=cls_name):
        assert _matches_window(101, keyword) is expected


# -----------------------------------------------------------------------------
# 2. Safe VS Code executable resolution (Code.exe, never shell=True/.cmd)
# -----------------------------------------------------------------------------

def test_vscode_maps_to_code_exe_and_resolves_safely(tmp_path):
    assert APP_MAP["vs code"] == "Code.exe"
    assert APP_MAP["visual studio code"] == "Code.exe"

    fake_install = tmp_path / "Microsoft VS Code"
    fake_bin = fake_install / "bin"
    fake_bin.mkdir(parents=True)
    fake_exe = fake_install / "Code.exe"
    fake_exe.write_bytes(b"")
    fake_cmd = fake_bin / "code.cmd"
    fake_cmd.write_text("@echo off", encoding="utf-8")

    def _fake_which(name: str):
        if name == "code.cmd":
            return str(fake_cmd)
        return None

    with patch("adam.tools.shutil.which", side_effect=_fake_which), \
         patch("adam.tools._lookup_windows_app_path", return_value=None), \
         patch.dict("adam.tools.os.environ", {"LOCALAPPDATA": str(tmp_path / "none"), "ProgramFiles": str(tmp_path / "none"), "ProgramFiles(x86)": str(tmp_path / "none")}):
        display, resolved, err = resolve_allowed_executable("vs code")

    assert err is None
    assert display == "VS Code"
    assert resolved is not None and Path(resolved) == fake_exe.resolve()
    assert resolved.lower().endswith("code.exe")


# -----------------------------------------------------------------------------
# 3. Fast-path regex separation: find/search -> search_files, open folder -> open_folder, open file -> find_and_open_file
# -----------------------------------------------------------------------------

def test_find_and_search_file_use_read_only_search_files():
    fake_search = {"success": True, "spoken_summary": "The most recently modified file in your allowed folders is report.txt, sir."}
    with patch("adam.tools.DesktopTools.search_files", return_value=fake_search) as mock_search, \
         patch("adam.tools.DesktopTools.find_and_open_file") as mock_open:
        r1 = dispatch_desktop_command("Adam, find file report")
        r2 = dispatch_desktop_command("search for file notes")
        r3 = dispatch_desktop_command("locate document resume")

    assert r1 == (True, fake_search["spoken_summary"])
    assert r2 == (True, fake_search["spoken_summary"])
    assert r3 == (True, fake_search["spoken_summary"])
    assert mock_search.call_count == 3
    mock_search.assert_any_call(folder="all", query="report")
    mock_search.assert_any_call(folder="all", query="notes")
    mock_search.assert_any_call(folder="all", query="resume")
    mock_open.assert_not_called()


def test_open_folder_routes_safely_and_rejects_unapproved_paths(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._list_explorer_hwnds", return_value=set()), \
         patch("adam.tools._wait_for_explorer_folder", return_value=(777, False)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen") as mock_popen, \
         patch("adam.tools.DesktopTools.find_and_open_file") as mock_open_file:
        res = dispatch_desktop_command("Open folder Downloads")
        assert res == (True, "I've opened your Downloads folder, sir.")
        mock_popen.assert_called_once_with([r"C:\Windows\explorer.exe", str(downloads.resolve())], shell=False)
        mock_open_file.assert_not_called()

        # Unapproved folder alias or traversal rejected safely
        ok_bad, msg_bad = DesktopTools.open_folder("..\\Windows")
        assert ok_bad is False
        assert "approved" in msg_bad.lower()
        ok_missing, _ = DesktopTools.open_folder("secret")
        assert ok_missing is False
        assert mock_popen.call_count == 1


def test_open_folder_focus_states_and_unverified_failure(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    base = [
        patch("adam.tools.is_workstation_locked", return_value=False),
        patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")),
        patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]),
        patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)),
        patch("adam.tools._list_explorer_hwnds", return_value={101}),
        patch("adam.tools.subprocess.Popen"),
    ]
    # 1. Opened without focus (another window holds focus)
    with base[0], base[1], base[2], base[3], base[4], base[5], \
         patch("adam.tools._wait_for_explorer_folder", return_value=(202, False)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(False, "focus_held_by_Chrome")):
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is True
    assert "opened your downloads folder" in msg.lower()
    assert "chrome" in msg.lower()

    # 2. Opened but no foreground window confirmed
    with base[0], base[1], base[2], base[3], base[4], base[5], \
         patch("adam.tools._wait_for_explorer_folder", return_value=(202, False)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(False, "no_foreground_window")):
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is True
    assert "couldn't confirm it has focus" in msg.lower()

    # 3. Unverified window creation MUST return False (never claim success from Popen alone)
    with base[0], base[1], base[2], base[3], base[4], base[5], \
         patch("adam.tools._wait_for_explorer_folder", return_value=(None, False)), \
         patch("adam.tools.bring_window_to_foreground") as mock_focus:
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is False
    assert "couldn't verify its window appeared" in msg.lower()
    mock_focus.assert_not_called()

    # 4. Safe error handling on Popen failure
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._list_explorer_hwnds", return_value=set()), \
         patch("adam.tools.subprocess.Popen", side_effect=OSError("access denied")):
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is False
    assert "couldn't open" in msg.lower()


def test_open_folder_ignores_unrelated_existing_explorer_windows():
    from adam.tools import _find_explorer_window_for_folder, _title_matches_folder

    assert _title_matches_folder("Downloads", "Downloads") is True
    assert _title_matches_folder("Downloads - File Explorer", "Downloads") is True
    assert _title_matches_folder("Documents", "Downloads") is False
    assert _title_matches_folder("Downloads_Archive", "Downloads") is False

    # Simulate existing unrelated 'Documents' (hwnd=11) + new 'Downloads' (hwnd=22) + Notepad 'Downloads' (hwnd=33)
    win_meta = {
        11: ("CabinetWClass", "Documents"),
        22: ("CabinetWClass", "Downloads - File Explorer"),
        33: ("Notepad", "Downloads - Notepad"),
    }

    def _fake_enum(cb, _extra):
        for hwnd in (11, 33, 22):
            cb(hwnd, None)

    with patch("adam.tools.win32gui.EnumWindows", side_effect=_fake_enum), \
         patch("adam.tools.win32gui.IsWindowVisible", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", return_value=False), \
         patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.GetClassName", side_effect=lambda h: win_meta[h][0]), \
         patch("adam.tools.win32gui.GetWindowText", side_effect=lambda h: win_meta[h][1]):
        assert _find_explorer_window_for_folder("Downloads", exclude_hwnds={11}) == 22
        assert _find_explorer_window_for_folder("Downloads", exclude_hwnds={11, 22}) is None


def test_wait_for_explorer_folder_timeout():
    from adam.tools import _wait_for_explorer_folder

    clock = {"t": 0.0}
    def _tick():
        clock["t"] += 1.0
        return clock["t"]

    with patch("adam.tools.time.monotonic", side_effect=_tick), \
         patch("adam.tools.time.sleep"), \
         patch("adam.tools._find_explorer_window_for_folder", return_value=None):
        hwnd, reused = _wait_for_explorer_folder("Downloads", set(), timeout_seconds=3.5)
    assert hwnd is None and reused is False


def test_explicit_open_file_preserved():
    with patch("adam.tools.DesktopTools.find_and_open_file", return_value=(True, "I've opened notes.txt for you, sir.")) as mock_open, \
         patch("adam.tools.DesktopTools.search_files") as mock_search:
        res = dispatch_desktop_command("open file notes")
    assert res == (True, "I've opened notes.txt for you, sir.")
    mock_open.assert_called_once_with("notes")
    mock_search.assert_not_called()


# -----------------------------------------------------------------------------
# 4. Pydantic ConfigDict(extra="forbid") on all desktop arg schemas
# -----------------------------------------------------------------------------

def test_desktop_arg_models_forbid_extra_keys():
    LaunchAppArgs(app_name="notepad")
    SetVolumeArgs(percent=50)
    MuteAudioArgs(mute=True)
    FindFileArgs(query="report")

    with pytest.raises(ValidationError):
        LaunchAppArgs(app_name="notepad", shell=True)
    with pytest.raises(ValidationError):
        SetVolumeArgs(percent=50, extra_field=1)
    with pytest.raises(ValidationError):
        MuteAudioArgs(mute=True, force=True)
    with pytest.raises(ValidationError):
        FindFileArgs(query="report", path="C:\\Windows")


# -----------------------------------------------------------------------------
# 5. Regular-file validation (stat.S_ISREG) in find_and_open_file
# -----------------------------------------------------------------------------

def test_find_and_open_file_skips_non_regular_files(tmp_path):
    note = tmp_path / "sample.txt"
    note.write_text("hello", encoding="utf-8")

    # Simulate non-regular st_mode (e.g. FIFO / special device)
    fake_stat = SimpleNamespace(st_mode=stat.S_IFIFO, st_file_attributes=0)
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[tmp_path]), \
         patch("adam.tools._is_reparse_point", return_value=False), \
         patch("adam.tools.os.lstat", return_value=fake_stat), \
         patch("adam.tools.os.startfile") as mock_start:
        ok, _msg = DesktopTools.find_and_open_file("sample")

    assert ok is False
    mock_start.assert_not_called()


# -----------------------------------------------------------------------------
# 6. Workstation lock fails closed on unexpected API exceptions
# -----------------------------------------------------------------------------

def test_is_workstation_locked_fails_closed_on_exception():
    with patch("adam.tools.ctypes.windll.user32.OpenInputDesktop", side_effect=OSError("desktop error")):
        assert is_workstation_locked() is True


# -----------------------------------------------------------------------------
# 7. Existing registry tools remain intact
# -----------------------------------------------------------------------------

def test_registry_tools_still_intact():
    reg = build_default_registry()
    names = {spec.name for spec in reg.list_tools(only_available=True)}
    for expected in ("launch_app", "set_volume", "mute_audio", "search_files", "find_and_open_file", "get_system_status", "skill_daily_planner"):
        assert expected in names
