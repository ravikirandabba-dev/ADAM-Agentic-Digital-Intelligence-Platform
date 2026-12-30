"""
Phase 3C.7 Regression Tests: Cold-Start Reliability & VS Code 'code' Alias.
All Win32 process/window checks and subprocess launches are mocked.
Zero applications are launched.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import psutil
import pytest

from adam.integrations import build_default_registry
from adam.tools import (
    APP_MAP,
    DesktopTools,
    _get_window_timeout_seconds,
    _matches_window,
    _window_matches_exe_identity,
    find_window,
    resolve_allowed_executable,
    wait_for_window,
)


# -----------------------------------------------------------------------------
# 1. VS Code aliases including bare 'code'
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("alias", ["code", "CODE", "vs code", "vscode", "visual studio code"])
def test_all_vscode_aliases_resolve_and_match_window(tmp_path, alias):
    assert APP_MAP[alias.lower()] == "Code.exe"
    fake_exe = tmp_path / "Code.exe"
    fake_exe.write_bytes(b"MZ")

    with patch("adam.tools.shutil.which", return_value=str(fake_exe)):
        display, resolved, err = resolve_allowed_executable(alias)

    assert err is None
    assert display == "VS Code"
    assert Path(resolved) == fake_exe.resolve()

    with patch("adam.tools.win32gui.IsWindowVisible", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", return_value=False), \
         patch("adam.tools.win32gui.GetWindowText", return_value="main.py - Visual Studio Code"), \
         patch("adam.tools.win32gui.GetClassName", return_value="Chrome_WidgetWin_1"):
        assert _matches_window(901, alias.lower()) is True


# -----------------------------------------------------------------------------
# 2. Cold-start timeout policy & ToolRegistry headroom
# -----------------------------------------------------------------------------

def test_cold_start_timeout_policy_and_registry_timeout():
    assert _get_window_timeout_seconds("msedge.exe") == 12.0
    assert _get_window_timeout_seconds("Code.exe") == 12.0
    assert _get_window_timeout_seconds("chrome.exe") == 3.5
    assert _get_window_timeout_seconds("notepad.exe") == 3.5
    assert _get_window_timeout_seconds("wt.exe") == 3.5

    reg = build_default_registry()
    launch_spec = reg.get("launch_app")
    assert launch_spec is not None
    assert launch_spec.timeout_seconds >= 15.0


# -----------------------------------------------------------------------------
# 3. Process / helper / WebView2 identity filtering
# -----------------------------------------------------------------------------

def test_window_matches_exe_identity_rejects_helpers_and_webview2():
    def _fake_proc(name: str, cmdline: list):
        p = MagicMock()
        p.name.return_value = name
        p.cmdline.return_value = cmdline
        return p

    # Legitimate main Edge window
    with patch("adam.tools.win32process.GetWindowThreadProcessId", return_value=(1, 100)), \
         patch("adam.tools.psutil.Process", return_value=_fake_proc("msedge.exe", ["msedge.exe"])):
        assert _window_matches_exe_identity(1, "msedge.exe") is True

    # WebView2 host rejected
    with patch("adam.tools.win32process.GetWindowThreadProcessId", return_value=(1, 101)), \
         patch("adam.tools.psutil.Process", return_value=_fake_proc("msedgewebview2.exe", ["msedgewebview2.exe"])):
        assert _window_matches_exe_identity(2, "msedge.exe") is False

    # Chromium/Electron renderer, GPU, and utility helpers rejected
    for flag in ("--type=renderer", "--type=gpu-process", "--type=utility", "--type=crashpad-handler"):
        with patch("adam.tools.win32process.GetWindowThreadProcessId", return_value=(1, 102)), \
             patch("adam.tools.psutil.Process", return_value=_fake_proc("Code.exe", ["Code.exe", flag])):
            assert _window_matches_exe_identity(3, "code.exe") is False

    # Mismatched executable rejected
    with patch("adam.tools.win32process.GetWindowThreadProcessId", return_value=(1, 103)), \
         patch("adam.tools.psutil.Process", return_value=_fake_proc("chrome.exe", ["chrome.exe"])):
        assert _window_matches_exe_identity(4, "msedge.exe") is False

    # psutil error fails closed
    with patch("adam.tools.win32process.GetWindowThreadProcessId", return_value=(1, 104)), \
         patch("adam.tools.psutil.Process", side_effect=psutil.NoSuchProcess(104)):
        assert _window_matches_exe_identity(5, "msedge.exe") is False


def test_find_window_skips_helper_and_selects_main_window():
    win_meta = {
        11: ("Chrome_WidgetWin_1", "New tab - Microsoft Edge", 201),  # WebView2 helper
        22: ("Chrome_WidgetWin_1", "Home - Microsoft Edge", 202),     # Real Edge main window
    }

    def _fake_enum(cb, _extra):
        for hwnd in (11, 22):
            cb(hwnd, None)

    def _fake_identity(hwnd, expected_exe):
        return hwnd == 22 and expected_exe == "msedge.exe"

    with patch("adam.tools.win32gui.EnumWindows", side_effect=_fake_enum), \
         patch("adam.tools.win32gui.IsWindowVisible", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", return_value=False), \
         patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.GetClassName", side_effect=lambda h: win_meta[h][0]), \
         patch("adam.tools.win32gui.GetWindowText", side_effect=lambda h: win_meta[h][1]), \
         patch("adam.tools._window_matches_exe_identity", side_effect=_fake_identity):
        assert find_window("microsoft edge", expected_exe="msedge.exe") == 22


# -----------------------------------------------------------------------------
# 4. Polling, cold-start launch timeouts, success & honest failure reporting
# -----------------------------------------------------------------------------

def test_wait_for_window_polls_and_returns_when_main_window_appears():
    clock = {"t": 0.0}

    def _tick():
        clock["t"] += 0.5
        return clock["t"]

    with patch("adam.tools.time.monotonic", side_effect=_tick), \
         patch("adam.tools.time.sleep"), \
         patch(
             "adam.tools.window_exists_anywhere",
             side_effect=[(None, False), (None, False), (555, True)],
         ) as mock_exists:
        hwnd, accessible = wait_for_window("code", timeout_seconds=12.0, expected_exe="code.exe")

    assert (hwnd, accessible) == (555, True)
    assert mock_exists.call_count == 3


@pytest.mark.parametrize(
    "app_input,display_name,exe_path,expected_exe,expected_timeout",
    [
        ("Microsoft Edge", "Microsoft Edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "msedge.exe", 12.0),
        ("code", "VS Code", r"C:\Users\user\AppData\Local\Programs\Microsoft VS Code\Code.exe", "code.exe", 12.0),
        ("Google Chrome", "Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", "chrome.exe", 3.5),
    ],
)
def test_launch_app_uses_expected_timeout_and_honest_running_process_message(
    app_input, display_name, exe_path, expected_exe, expected_timeout
):
    fake_proc = MagicMock()
    fake_proc.poll.return_value = None  # Process is alive, but no main window appeared

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=(display_name, exe_path, None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(None, False)) as mock_wait, \
         patch("adam.tools.subprocess.Popen", return_value=fake_proc) as mock_popen:
        ok, msg = DesktopTools.launch_app(app_input)

    mock_popen.assert_called_once_with([exe_path], shell=False)
    mock_wait.assert_called_once_with(
        app_input.strip().lower(),
        timeout_seconds=expected_timeout,
        expected_exe=expected_exe,
    )
    assert ok is False
    assert f"within {expected_timeout:g} seconds" in msg
    assert "i've opened" not in msg.lower()


def test_launch_app_code_alias_succeeds_only_with_visible_focused_window():
    fake_proc = MagicMock()
    fake_proc.poll.return_value = None

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("VS Code", r"C:\VSCode\Code.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(777, True)), \
         patch("adam.tools.bring_window_to_foreground", return_value=(True, "focused")), \
         patch("adam.tools.subprocess.Popen", return_value=fake_proc):
        ok, msg = DesktopTools.launch_app("code")

    assert ok is True
    assert msg == "I've opened VS Code, sir."


def test_launch_app_popen_failure_and_security_guards_intact():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("VS Code", r"C:\VSCode\Code.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.subprocess.Popen", side_effect=OSError("access denied")):
        ok, msg = DesktopTools.launch_app("code")
    assert ok is False
    assert "couldn't bring up vs code" in msg.lower()

    # Hidden desktop still refuses before Popen
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("VS Code", r"C:\VSCode\Code.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(False, "isolated_desktop:exebox-TEST")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok2, msg2 = DesktopTools.launch_app("code")
    assert ok2 is False
    assert "hidden background desktop" in msg2.lower()
    mock_popen.assert_not_called()

    # Injection still blocked
    ok3, _ = DesktopTools.launch_app("code & whoami")
    assert ok3 is False
