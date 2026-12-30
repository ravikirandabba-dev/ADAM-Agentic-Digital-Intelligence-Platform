"""
Phase 3C.6 Regression Tests: Windows Application Launch, Visibility & Focus Validation.
All Win32 desktop checks, window enumerations, focus calls, and subprocess launches
are mocked so zero applications or folders are spawned during automated testing.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from adam.tools import (
    APP_MAP,
    DesktopTools,
    _matches_window,
    resolve_allowed_executable,
)


# -----------------------------------------------------------------------------
# 1. Executable resolution coverage for target Phase 3C.6 apps
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "alias,expected_display,expected_exe",
    [
        ("chrome", "Google Chrome", "chrome.exe"),
        ("google chrome", "Google Chrome", "chrome.exe"),
        ("edge", "Microsoft Edge", "msedge.exe"),
        ("microsoft edge", "Microsoft Edge", "msedge.exe"),
        ("vs code", "VS Code", "Code.exe"),
        ("vscode", "VS Code", "Code.exe"),
        ("visual studio code", "VS Code", "Code.exe"),
        ("terminal", "Terminal", "wt.exe"),
        ("windows terminal", "Terminal", "wt.exe"),
    ],
)
def test_target_app_aliases_resolve_cleanly(tmp_path, alias, expected_display, expected_exe):
    assert APP_MAP[alias] == expected_exe
    fake_exe = tmp_path / expected_exe
    fake_exe.write_bytes(b"MZ")

    with patch("adam.tools.shutil.which", return_value=str(fake_exe)):
        display, resolved, err = resolve_allowed_executable(alias)

    assert err is None
    assert display == expected_display
    assert Path(resolved) == fake_exe.resolve()


# -----------------------------------------------------------------------------
# 2. Visible-window detection + strict focus verification for all four apps
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "app_input,display_name,exe_path,win_cls,win_title",
    [
        ("Google Chrome", "Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "Chrome_WidgetWin_1", "Home - Google Chrome"),
        ("Microsoft Edge", "Microsoft Edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "Chrome_WidgetWin_1", "New tab - Microsoft Edge"),
        ("vscode", "VS Code", r"C:\Users\user\AppData\Local\Programs\Microsoft VS Code\Code.exe", "Chrome_WidgetWin_1", "app.py - Visual Studio Code"),
        ("Windows Terminal", "Terminal", r"C:\Users\user\AppData\Local\Microsoft\WindowsApps\wt.exe", "CASCADIA_HOSTING_WINDOW_CLASS", "Windows PowerShell"),
    ],
)
def test_target_apps_launch_verify_window_and_focus(app_input, display_name, exe_path, win_cls, win_title):
    # Verify strict window class/title matching
    with patch("adam.tools.win32gui.IsWindowVisible", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", return_value=False), \
         patch("adam.tools.win32gui.GetWindowText", return_value=win_title), \
         patch("adam.tools.win32gui.GetClassName", return_value=win_cls):
        assert _matches_window(500, app_input.lower()) is True

    # 1. Existing window found & focus confirmed
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=(display_name, exe_path, None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(500, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app(app_input)
    assert ok is True
    assert msg == f"{display_name}'s in front of you, sir."
    mock_popen.assert_not_called()

    # 2. Fresh launch -> window visible & focus confirmed
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=(display_name, exe_path, None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(600, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app(app_input)
    assert ok is True
    assert msg == f"I've opened {display_name}, sir."
    mock_popen.assert_called_once_with([exe_path], shell=False)

    # 3. Fresh launch -> window never appears within timeout -> truthful failure
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=(display_name, exe_path, None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(None, False)), \
         patch("adam.tools.bring_window_to_foreground") as mock_focus, \
         patch("adam.tools.subprocess.Popen"):
        ok, msg = DesktopTools.launch_app(app_input)
    assert ok is False
    assert "couldn't verify its window appeared" in msg.lower()
    assert "i've opened" not in msg.lower()
    mock_focus.assert_not_called()

    # 4. Fresh launch -> window appears but focus unverified (no_foreground_window) -> truthful failure
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=(display_name, exe_path, None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(600, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(False, "no_foreground_window")), \
         patch("adam.tools.subprocess.Popen"):
        ok, msg = DesktopTools.launch_app(app_input)
    assert ok is False
    assert "couldn't confirm" in msg.lower()
    assert "i've opened" not in msg.lower()


# -----------------------------------------------------------------------------
# 3. Failure handling: Popen error, focus held by another window, open_folder
# -----------------------------------------------------------------------------

def test_launch_app_handles_popen_failure_and_focus_held_honestly():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Microsoft Edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.subprocess.Popen", side_effect=OSError("launch denied")):
        ok, msg = DesktopTools.launch_app("edge")
    assert ok is False
    assert "couldn't bring up microsoft edge" in msg.lower()

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(700, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(False, "focus_held_by_Notepad")), \
         patch("adam.tools.subprocess.Popen"):
        ok, msg = DesktopTools.launch_app("chrome")
    assert ok is True
    assert "windows kept focus on notepad" in msg.lower()


def test_open_folder_interactive_desktop_guard_and_verification(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    # Hidden desktop -> refused before Popen
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(False, "isolated_desktop:exebox-TEST")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is False
    assert "hidden background desktop" in msg.lower()
    mock_popen.assert_not_called()

    # Interactive desktop -> verified Explorer window + focus confirmed
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools._list_explorer_hwnds", return_value=set()), \
         patch("adam.tools._wait_for_explorer_folder", return_value=(888, False)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is True
    assert msg == "I've opened your Downloads folder, sir."
    mock_popen.assert_called_once_with([r"C:\Windows\explorer.exe", str(downloads.resolve())], shell=False)

    # Interactive desktop -> Explorer window never verified -> failure
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools._list_explorer_hwnds", return_value=set()), \
         patch("adam.tools._wait_for_explorer_folder", return_value=(None, False)), \
         patch("adam.tools.subprocess.Popen"):
        ok, msg = DesktopTools.open_folder("downloads")
    assert ok is False
    assert "couldn't verify its window appeared" in msg.lower()
