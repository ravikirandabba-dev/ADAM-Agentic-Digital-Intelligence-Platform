"""
Phase 0 Security & Foundation Hardening Regression Tests.
Verifies command execution safety, window verification truthfulness,
file-search sandboxing, API key header hygiene, error sanitization,
central permission enforcement, IPC auth/framing, diagnostic redaction,
and elimination of duplicate STT calls.
"""

import json
import os
import socket
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from adam.diagnostics import DiagnosticTracker
from adam.models import GeminiModelAdapter
from adam.permissions import PermissionsManager
from adam.security import (
    redact_sensitive,
    sanitize_error_message,
    verify_ipc_token,
    send_framed_json,
    recv_framed_json,
)
from adam.tools import (
    DesktopTools,
    bring_window_to_foreground,
    dispatch_desktop_command,
    resolve_allowed_executable,
)


# -----------------------------------------------------------------------------
# A. Command execution security
# -----------------------------------------------------------------------------

def test_command_injection_blocked():
    for malicious in [
        "notepad & calc.exe",
        "notepad; whoami",
        "notepad | dir",
        "$(calc)",
        "../system32/cmd.exe",
        "C:\\Windows\\System32\\cmd.exe",
    ]:
        display, exe, err = resolve_allowed_executable(malicious)
        assert exe is None, f"Should reject malicious app name: {malicious}"
        assert err is not None

        ok, msg = DesktopTools.launch_app(malicious)
        assert ok is False


def test_unknown_app_not_launched():
    with patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("nonexistent_app_xyz")
        assert ok is False
        assert "approved apps" in msg.lower()
        mock_popen.assert_not_called()


def test_launch_app_uses_shell_false():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(True, "Default")), \
         patch("adam.tools.window_exists_anywhere", return_value=(None, False)), \
         patch("adam.tools.wait_for_window", return_value=(None, False)), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("notepad")
        mock_popen.assert_called_once()
        args, kwargs = mock_popen.call_args
        assert isinstance(args[0], list)
        assert kwargs.get("shell") is False
        # Must NOT report success when window could not be verified!
        assert ok is False
        assert "couldn't verify" in msg.lower()


def test_dispatch_unknown_app_passes_to_llm():
    # Unknown target should return None so conversational AI handles it safely
    assert dispatch_desktop_command("open somethingunknown123") is None
    assert dispatch_desktop_command("open https://example.com") is None


# -----------------------------------------------------------------------------
# B. Desktop control correctness
# -----------------------------------------------------------------------------

def test_invalid_hwnd_does_not_raise_error_1400():
    ok, detail = bring_window_to_foreground(999999999)
    assert ok is False
    assert detail == "invalid_window_handle"


def test_zero_foreground_window_never_reports_focused():
    with patch("adam.tools.win32gui.IsWindow", return_value=True), \
         patch("adam.tools.win32gui.IsIconic", return_value=False), \
         patch("adam.tools.win32gui.ShowWindow"), \
         patch("adam.tools.win32gui.SetWindowPos"), \
         patch("adam.tools.win32gui.SetForegroundWindow"), \
         patch("adam.tools.win32gui.BringWindowToTop"), \
         patch("adam.tools.win32gui.GetForegroundWindow", return_value=0), \
         patch("adam.tools.ctypes.windll.user32.keybd_event"), \
         patch("adam.tools.ctypes.windll.user32.SwitchToThisWindow"):
        ok, detail = bring_window_to_foreground(12345)
        assert ok is False
        assert detail == "no_foreground_window"


def test_open_file_not_shadowed_by_open_app():
    with patch("adam.tools.DesktopTools.find_and_open_file", return_value=(True, "I've opened notes.txt for you, sir.")) as mock_find, \
         patch("adam.tools.DesktopTools.launch_app") as mock_launch:
        res = dispatch_desktop_command("Adam, open file notes")
        assert res is not None
        mock_find.assert_called_once_with("notes")
        mock_launch.assert_not_called()

        res2 = dispatch_desktop_command("open document report")
        assert res2 is not None
        assert mock_find.call_count == 2
        mock_launch.assert_not_called()


def test_mute_volume_respects_workstation_lock():
    with patch("adam.tools.is_workstation_locked", return_value=True), \
         patch("adam.tools.PermissionsManager.pause_when_locked", return_value=True), \
         patch("adam.tools.AudioUtilities.GetSpeakers") as mock_spk:
        ok, msg = DesktopTools.mute_volume(True)
        assert ok is False
        assert "locked" in msg.lower()
        mock_spk.assert_not_called()


# -----------------------------------------------------------------------------
# C. File-search safety
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".exe", ".bat", ".cmd", ".ps1", ".msi", ".vbs", ".js", ".py"])
def test_file_search_blocks_executable_and_script_extensions(tmp_path, ext):
    bad_file = tmp_path / f"mytest{ext}"
    bad_file.write_text("echo test", encoding="utf-8")

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[tmp_path]), \
         patch("adam.tools.os.startfile") as mock_start:
        ok, msg = DesktopTools.find_and_open_file("mytest")
        assert ok is False
        assert "blocking" in msg.lower()
        mock_start.assert_not_called()


def test_file_search_blocks_path_traversal(tmp_path):
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[tmp_path]), \
         patch("adam.tools.os.startfile") as mock_start:
        for query in ["../secret.txt", "..\\secret.txt", "C:\\Windows\\win.ini", "sub/file.txt"]:
            ok, msg = DesktopTools.find_and_open_file(query)
            assert ok is False
            mock_start.assert_not_called()


def test_file_search_opens_safe_text_file(tmp_path):
    safe_file = tmp_path / "meeting_notes.txt"
    safe_file.write_text("hello", encoding="utf-8")

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[tmp_path]), \
         patch("adam.tools.os.startfile") as mock_start:
        ok, msg = DesktopTools.find_and_open_file("meeting_notes")
        assert ok is True
        assert "meeting_notes.txt" in msg
        mock_start.assert_called_once_with(str(safe_file.resolve()))


def test_file_search_skips_symlinks(tmp_path):
    outside = tmp_path / "outside"
    allowed = tmp_path / "allowed"
    outside.mkdir()
    allowed.mkdir()
    secret = outside / "target_note.txt"
    secret.write_text("outside", encoding="utf-8")
    link = allowed / "linked_note.txt"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("Symlink creation requires developer mode or elevated privilege on Windows.")

    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.PermissionsManager.get_allowed_directories", return_value=[allowed]), \
         patch("adam.tools.os.startfile") as mock_start:
        ok, _ = DesktopTools.find_and_open_file("linked_note")
        assert ok is False
        mock_start.assert_not_called()


# -----------------------------------------------------------------------------
# D. Gemini/API security & error sanitization
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_uses_header_not_url_query_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()

    captured = {}

    class FakeStreamResp:
        status_code = 401
        async def aread(self):
            return b'{"error": {"message": "bad key AIzaFakeTestKey1234567890abcdefgh"}}'
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass
        def stream(self, method, url, headers=None, json=None):
            captured["method"] = method
            captured["url"] = url
            captured["headers"] = headers or {}
            return FakeStreamResp()
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False

    with patch("adam.models.httpx.AsyncClient", FakeClient):
        with pytest.raises(RuntimeError) as exc_info:
            async for _ in adapter.stream_response([{"role": "user", "content": "hi"}], "sys"):
                pass

    assert "key=" not in captured["url"]
    assert captured["headers"].get("x-goog-api-key") == "AIzaFakeTestKey1234567890abcdefgh"
    assert "AIzaFakeTestKey" not in str(exc_info.value)
    assert "Authentication failed" in str(exc_info.value)


def test_secret_redaction_and_error_sanitization():
    sample = "POST https://api.example.com?key=SECRET123 Authorization: Bearer abc.def.ghi ntn_1234567890abcdef"
    redacted = redact_sensitive(sample)
    assert "SECRET123" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "ntn_1234567890abcdef" not in redacted

    err_msg = sanitize_error_message('{"error": "key=AIza0123456789abcdefghijklmnop"}', service_name="Gemini")
    assert "AIza" not in err_msg
    assert "{" not in err_msg


# -----------------------------------------------------------------------------
# E. Central permission enforcement & no silent defaults
# -----------------------------------------------------------------------------

def test_structured_action_cannot_bypass_confirmation_or_validation():
    ok, msg = DesktopTools.execute_structured_action("send_email", {"to": "test@example.com"})
    assert ok is False
    assert "confirmation" in msg.lower()

    ok2, msg2 = DesktopTools.execute_structured_action("delete_file", {"path": "x.txt"})
    assert ok2 is False
    assert "confirmation" in msg2.lower()

    # Missing app_name must NOT silently open notepad!
    with patch("adam.tools.DesktopTools.launch_app") as mock_launch:
        ok3, _ = DesktopTools.execute_structured_action("launch_app", {})
        assert ok3 is False
        mock_launch.assert_not_called()

    # Missing / invalid volume must NOT silently set volume to 50!
    with patch("adam.tools.DesktopTools.set_volume") as mock_vol:
        ok4, _ = DesktopTools.execute_structured_action("set_volume", {})
        assert ok4 is False
        ok5, _ = DesktopTools.execute_structured_action("set_volume", {"percent": 250})
        assert ok5 is False
        mock_vol.assert_not_called()


def test_connectors_status_truthful():
    connectors = PermissionsManager.get_connectors()
    assert connectors["web_browser"]["status"] == "not_implemented"
    assert connectors["web_browser"]["verified"] is False


# -----------------------------------------------------------------------------
# F. IPC auth, framing, and diagnostic redaction
# -----------------------------------------------------------------------------

def test_ipc_token_verification():
    token = "a" * 64
    assert verify_ipc_token(token, expected=token) is True
    assert verify_ipc_token("b" * 64, expected=token) is False
    assert verify_ipc_token("", expected=token) is False
    assert verify_ipc_token(None, expected=token) is False


def test_ipc_framed_json_handles_large_payload():
    big_payload = {"status": "ok", "data": "x" * 40000}
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind(("127.0.0.1", 0))
    port = server_sock.getsockname()[1]
    server_sock.listen(1)
    received = {}

    def _srv():
        conn, _ = server_sock.accept()
        try:
            received["msg"] = recv_framed_json(conn)
        finally:
            conn.close()
            server_sock.close()

    t = threading.Thread(target=_srv, daemon=True)
    t.start()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
        cli.connect(("127.0.0.1", port))
        send_framed_json(cli, big_payload)
    t.join(timeout=3.0)
    assert received["msg"] == big_payload


def test_diagnostics_redacts_sensitive_content_by_default():
    tracker = DiagnosticTracker(max_records=10)
    tracker.set_sensitive_logging(False)
    tracker.record_event(
        "TRANSCRIBED",
        "Private note with Bearer supersecrettoken12345",
        recognized_words="Email Ravi my password=mysecretpass",
        action_route="Conversational AI",
        result="Sensitive email content",
        spoken_text="Reading private content",
    )
    rec = tracker.get_records()[-1]
    assert "supersecrettoken12345" not in rec["detail"]
    assert "mysecretpass" not in str(rec["recognized_words"])
    assert "REDACTED" in str(rec["recognized_words"])
    assert "REDACTED" in str(rec["result"])
    assert "REDACTED" in str(rec["spoken_text"])
    assert rec["action_route"] == "Conversational AI"


# -----------------------------------------------------------------------------
# G. Duplicate transcribe_audio elimination & gitignore check
# -----------------------------------------------------------------------------

def test_daemon_does_not_call_transcribe_twice():
    from adam_daemon import AdamDaemon

    daemon = AdamDaemon()
    daemon.pipeline = MagicMock()
    daemon.pipeline.transcribe_audio.return_value = "What is the capital of France?"

    async def _fake_run_with_tools(*args, **kwargs):
        return "It's Paris, sir.", []

    fake_adapter = MagicMock()
    fake_adapter.provider_name = "TestProvider"
    fake_adapter.model_name = "test-model"
    fake_adapter.run_with_tools = _fake_run_with_tools

    with patch.object(daemon.model_router, "run_with_tools", side_effect=_fake_run_with_tools), \
         patch("adam_daemon.UnifiedVoiceManager.speak"):
        daemon._process_speech_turn(b"\x00" * 8000)

    assert daemon.pipeline.transcribe_audio.call_count == 1


def test_gitignore_excludes_oauth_secrets():
    gitignore = (Path(__file__).resolve().parent.parent / ".gitignore").read_text(encoding="utf-8")
    for pattern in ["credentials.json", "client_secret*.json", "token.json", "*.pickle", ".adam_ipc_token"]:
        assert pattern in gitignore, f"Missing {pattern} in .gitignore"
