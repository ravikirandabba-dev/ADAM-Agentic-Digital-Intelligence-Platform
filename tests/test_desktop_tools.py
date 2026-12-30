import time
import win32gui
import pytest
from adam.tools import (
    DesktopTools,
    _is_on_interactive_desktop,
    dispatch_desktop_command,
    find_window,
    bring_window_to_foreground,
    is_workstation_locked,
    normalize_command_text,
    extract_structured_action,
    clean_text_for_speech
)
from adam.permissions import PermissionsManager


def test_workstation_lock_detection():
    locked = is_workstation_locked()
    assert isinstance(locked, bool)


def test_normalize_command_text():
    assert normalize_command_text("Adam, open Notepad") == "open Notepad"
    assert normalize_command_text("Hey Adam, please open Notepad") == "open Notepad"
    assert normalize_command_text("Adam: launch calculator") == "launch calculator"
    assert normalize_command_text("Can you please open Chrome") == "open Chrome"
    assert normalize_command_text("Open Notepad") == "Open Notepad"


def _close_accessible_notepad_windows():
    hwnds = []
    def cb(h, acc):
        try:
            if win32gui.IsWindow(h) and win32gui.IsWindowVisible(h):
                title = win32gui.GetWindowText(h).lower()
                cls = win32gui.GetClassName(h).lower()
                if cls == "notepad" or title == "notepad" or title.endswith("- notepad"):
                    acc.append(h)
        except Exception:
            pass
    win32gui.EnumWindows(cb, hwnds)
    for h in hwnds:
        try:
            if win32gui.IsWindow(h):
                win32gui.PostMessage(h, 0x0010, 0, 0)
        except Exception:
            pass


def _require_interactive_desktop():
    on_interactive, reason = _is_on_interactive_desktop()
    if not on_interactive:
        pytest.skip(f"Physical GUI test requires the interactive Windows desktop (current check: {reason}).")


def test_open_notepad_and_verify_window_and_focus():
    _require_interactive_desktop()
    _close_accessible_notepad_windows()
    time.sleep(0.4)

    success, message = DesktopTools.launch_app("notepad")
    assert success is True
    assert "Notepad" in message
    assert "sir" in message

    # Second call should recognize existing window (local or interactive desktop)
    success2, message2 = DesktopTools.launch_app("notepad")
    assert success2 is True
    assert "Notepad" in message2
    assert "sir" in message2

    # Clean up only windows accessible on this desktop (avoids cross-desktop Error 1400)
    hwnd = find_window("notepad", include_input_desktop=False)
    if hwnd and win32gui.IsWindow(hwnd):
        win32gui.PostMessage(hwnd, 0x0010, 0, 0)


def test_dispatch_command_open_notepad_variations():
    _require_interactive_desktop()
    for phrase in ["Open Notepad", "Adam, open Notepad", "Hey Adam, please open Notepad"]:
        result = dispatch_desktop_command(phrase)
        assert result is not None, f"Failed on phrase: {phrase}"
        success, msg = result
        assert success is True
        assert "Notepad" in msg
        assert "sir" in msg

        time.sleep(0.2)
        hwnd = find_window("notepad", include_input_desktop=False)
        if hwnd and win32gui.IsWindow(hwnd):
            win32gui.PostMessage(hwnd, 0x0010, 0, 0)


def test_dispatch_command_volume_control():
    result = dispatch_desktop_command("Adam, set volume to 45%")
    assert result is not None
    success, msg = result
    assert success is True
    assert "45" in msg
    assert "sir" in msg


def test_safety_restriction_blocks_destructive_action():
    result = dispatch_desktop_command("Adam, permanently delete my documents")
    assert result is not None
    success, msg = result
    assert success is False
    assert "confirmation" in msg.lower()
    assert "sir" in msg


def test_conversational_text_passes_through():
    result = dispatch_desktop_command("What is 25 times 4?")
    assert result is None
    result2 = dispatch_desktop_command("Adam, what is half of that?")
    assert result2 is None
    result3 = dispatch_desktop_command("What are parameters in Python?")
    assert result3 is None


def test_extract_structured_action_from_json():
    raw_json = '{\n  "action": "launch_app",\n  "parameters": {\n    "app_name": "notepad"\n  }\n}'
    action_data = extract_structured_action(raw_json)
    assert action_data is not None
    act, params, preamble, candidate = action_data
    assert act == "launch_app"
    assert params.get("app_name") == "notepad"

    mixed_text = 'Right away, sir.\n\n```json\n{\n  "action": "launch_app",\n  "parameters": {"app_name": "notepad"}\n}\n```'
    action_data2 = extract_structured_action(mixed_text)
    assert action_data2 is not None
    act2, params2, preamble2, _ = action_data2
    assert act2 == "launch_app"
    assert "Right away" in preamble2


def test_extract_structured_action_ignores_normal_conversation():
    python_qa = "In Python, parameters are the variables defined in a function's declaration, sir. For example: def greet(name): where name is a parameter."
    assert extract_structured_action(python_qa) is None

    dict_code = "Here is how you define a dict in Python:\n```python\ndata = {'name': 'test', 'value': 42}\n```"
    assert extract_structured_action(dict_code) is None


def test_clean_text_for_speech():
    markdown = "Here is the [link](https://example.com) for **Notepad** with `code` syntax."
    cleaned = clean_text_for_speech(markdown)
    assert "https://" not in cleaned
    assert "link" in cleaned
    assert "*" not in cleaned
    assert "`" not in cleaned
    assert "Notepad" in cleaned
