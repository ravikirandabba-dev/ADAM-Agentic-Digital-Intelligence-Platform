"""
Phase 3C.4 Tests: Interactive Windows Desktop Isolation Guard.
All Win32 desktop queries, window checks, and subprocess launches are mocked.
Zero applications or folders are opened.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from adam.tools import (
    DesktopTools,
    _get_desktop_name,
    _is_on_interactive_desktop,
)


# -----------------------------------------------------------------------------
# 1. Desktop identity detection (interactive, isolated/hidden, fail-closed)
# -----------------------------------------------------------------------------

def test_interactive_desktop_match_returns_true():
    with patch("adam.tools.ctypes.windll.kernel32.GetCurrentThreadId", return_value=111), \
         patch("adam.tools.ctypes.windll.user32.GetThreadDesktop", return_value=10), \
         patch("adam.tools.ctypes.windll.user32.OpenInputDesktop", return_value=20), \
         patch("adam.tools.ctypes.windll.user32.CloseDesktop") as mock_close, \
         patch("adam.tools._get_desktop_name", side_effect=["Default", "Default"]):
        ok, detail = _is_on_interactive_desktop()

    assert ok is True
    assert detail == "Default"
    mock_close.assert_called_once_with(20)


def test_hidden_desktop_detected_and_handle_closed():
    with patch("adam.tools.ctypes.windll.kernel32.GetCurrentThreadId", return_value=111), \
         patch("adam.tools.ctypes.windll.user32.GetThreadDesktop", return_value=10), \
         patch("adam.tools.ctypes.windll.user32.OpenInputDesktop", return_value=20), \
         patch("adam.tools.ctypes.windll.user32.CloseDesktop") as mock_close, \
         patch("adam.tools._get_desktop_name", side_effect=["exebox-HIDDEN123", "Default"]):
        ok, detail = _is_on_interactive_desktop()

    assert ok is False
    assert detail == "isolated_desktop:exebox-HIDDEN123"
    mock_close.assert_called_once_with(20)


def test_desktop_detection_api_failures_fail_closed():
    # Missing input desktop handle
    with patch("adam.tools.ctypes.windll.kernel32.GetCurrentThreadId", return_value=111), \
         patch("adam.tools.ctypes.windll.user32.GetThreadDesktop", return_value=10), \
         patch("adam.tools.ctypes.windll.user32.OpenInputDesktop", return_value=0), \
         patch("adam.tools._get_desktop_name", return_value="Default"):
        ok, detail = _is_on_interactive_desktop()
    assert ok is False
    assert detail == "unknown_input_desktop"

    # Unreadable current desktop name
    with patch("adam.tools.ctypes.windll.kernel32.GetCurrentThreadId", return_value=111), \
         patch("adam.tools.ctypes.windll.user32.GetThreadDesktop", return_value=10), \
         patch("adam.tools._get_desktop_name", return_value=None):
        ok, detail = _is_on_interactive_desktop()
    assert ok is False
    assert detail == "unknown_current_desktop"

    # Unexpected exception fails closed
    with patch("adam.tools.ctypes.windll.kernel32.GetCurrentThreadId", side_effect=OSError("win32 boom")):
        ok, detail = _is_on_interactive_desktop()
    assert ok is False
    assert detail == "desktop_check_error"

    # _get_desktop_name handles invalid handle and API error
    assert _get_desktop_name(0) is None
    with patch("adam.tools.ctypes.windll.user32.GetUserObjectInformationW", return_value=0):
        assert _get_desktop_name(10) is None


# -----------------------------------------------------------------------------
# 2. launch_app() and open_folder() guard enforcement BEFORE Popen
# -----------------------------------------------------------------------------

def test_launch_app_refuses_on_hidden_desktop_before_popen():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Notepad", r"C:\Windows\System32\notepad.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(False, "isolated_desktop:exebox-XYZ")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("notepad")

    assert ok is False
    assert "hidden background desktop" in msg.lower()
    assert "i've opened" not in msg.lower()
    mock_popen.assert_not_called()


def test_launch_app_fails_closed_when_desktop_check_errors_before_popen():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(False, "desktop_check_error")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("chrome")

    assert ok is False
    assert "couldn't verify" in msg.lower()
    assert "i've opened" not in msg.lower()
    mock_popen.assert_not_called()


def test_open_folder_refuses_on_hidden_desktop_before_popen(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.tools.resolve_allowed_executable", return_value=("File Explorer", r"C:\Windows\explorer.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(False, "isolated_desktop:exebox-XYZ")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.open_folder("downloads")

    assert ok is False
    assert "hidden background desktop" in msg.lower()
    assert "i've opened" not in msg.lower()
    mock_popen.assert_not_called()


def test_interactive_desktop_permits_launch_flow_and_verifies_focus():
    # Verified focus -> success
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Notepad", r"C:\Windows\System32\notepad.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(4242, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("notepad")

    assert ok is True
    assert msg == "I've opened Notepad, sir."
    mock_popen.assert_called_once_with([r"C:\Windows\System32\notepad.exe"], shell=False)


def test_launch_app_no_false_success_when_focus_unverified():
    # New launch with no_foreground_window -> must NOT report success or "I've opened"
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Notepad", r"C:\Windows\System32\notepad.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(4242, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(False, "no_foreground_window")), \
         patch("adam.tools.subprocess.Popen"):
        ok, msg = DesktopTools.launch_app("notepad")

    assert ok is False
    assert "i've opened" not in msg.lower()
    assert "couldn't confirm" in msg.lower()

    # Existing window inaccessible on another desktop -> must NOT report success
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(9999, False)), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok2, msg2 = DesktopTools.launch_app("chrome")

    assert ok2 is False
    assert "another desktop" in msg2.lower()
    mock_popen.assert_not_called()
