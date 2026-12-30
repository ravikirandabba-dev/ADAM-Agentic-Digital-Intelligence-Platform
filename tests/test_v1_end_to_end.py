"""
ADAM v1 — End-to-End Acceptance Scenarios & Ollama Memory Budget Integration Tests.
All destructive actions, SQLite databases, subprocesses, audio hardware, and LLM calls
are isolated with tmp_path or deterministic mocks. Zero real apps/files are modified.
"""

import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adam.audio import UnifiedAudioPipeline
from adam.developer import DeveloperAssistant
from adam.integrations import build_default_registry
from adam.integrations.results import ToolResult
from adam.memory import MemoryManager
from adam.ollama_adapter import (
    MAX_OLLAMA_MEMORY_CHARS,
    MAX_OLLAMA_TOOLS,
    build_compact_ollama_system_prompt,
    extract_bounded_memory_block,
    select_ollama_tools,
)
from adam.planner import TaskPlanner
from adam.productivity import ProductivityManager
from adam.tools import DesktopTools
import adam_daemon


class _FakeCancel:
    def __init__(self):
        self.is_cancelled = False

    def cancel(self):
        self.is_cancelled = True


def _make_v1_daemon(tmp_path, *, exec_fn=None):
    real_reg = build_default_registry()
    reg = MagicMock()
    reg.get.side_effect = real_reg.get
    reg.list_tools.side_effect = real_reg.list_tools
    reg.get_ollama_tools.side_effect = real_reg.get_ollama_tools
    reg.execute = AsyncMock(
        side_effect=exec_fn
        if exec_fn
        else lambda name, args, confirmed=False, cancel_token=None: ToolResult.ok(
            name, f"Completed {name}, sir.", args
        )
    )

    mem = MemoryManager(db_path=tmp_path / "mem.db")
    prod = ProductivityManager(db_path=tmp_path / "prod.db")
    dev = DeveloperAssistant(project_root=tmp_path / "proj")
    (tmp_path / "proj").mkdir(exist_ok=True)

    with patch("adam_daemon.build_default_registry", return_value=reg), \
         patch("adam_daemon.MemoryManager", return_value=mem), \
         patch("adam_daemon.ProductivityManager", return_value=prod), \
         patch("adam_daemon.DeveloperAssistant", return_value=dev), \
         patch("adam_daemon.AdamDaemon._init_model_router") as mock_r:
        router = MagicMock()
        router.model_name = "qwen3:1.7b"
        router.get_status.return_value = {"primary_provider": "gemini", "last_provider_used": "ollama"}
        router.run_with_tools = AsyncMock(return_value=("I'm here to help, sir.", []))
        router.aclose = AsyncMock()
        mock_r.return_value = router
        daemon = adam_daemon.AdamDaemon()

    daemon.running = True
    daemon.pipeline = None
    return daemon, reg, mem, prod, dev


# Scenario 1: Natural conversation & follow-up references
def test_e2e_natural_conversation_and_followups(tmp_path):
    daemon, _, mem, prod, _ = _make_v1_daemon(tmp_path)
    try:
        with patch("adam_daemon.UnifiedVoiceManager.speak"), \
             patch("adam_daemon.dispatch_desktop_command", return_value=(True, "I've opened your Downloads folder, sir, though I couldn't confirm it has focus.")):
            daemon._execute_command_text("open folder downloads", is_typed=True)

        with patch("adam_daemon.UnifiedVoiceManager.speak"), \
             patch("adam_daemon.dispatch_desktop_command", return_value=None):
            daemon._execute_command_text("why", is_typed=True)

        ctx = daemon.model_router.run_with_tools.call_args.args[0]
        assert any("downloads" in m["content"].lower() for m in ctx)
        assert any("focus" in m["content"].lower() for m in ctx)

        with patch("adam_daemon.UnifiedVoiceManager.speak"):
            clar = daemon._execute_command_text("open", is_typed=True)
            assert "what would you like me to open" in clar.lower()
    finally:
        prod.stop()
        mem.close()


# Scenario 2: Multi-step desktop commands via TaskPlanner + ToolRegistry
def test_e2e_multi_step_desktop_plan(tmp_path):
    calls = []

    async def _exec(name, args, confirmed=False, cancel_token=None):
        calls.append((name, args))
        return ToolResult.ok(name, f"Done {name}, sir.", args)

    daemon, _, mem, prod, _ = _make_v1_daemon(tmp_path, exec_fn=_exec)
    try:
        with patch("adam_daemon.UnifiedVoiceManager.speak"):
            reply = daemon._execute_command_text("Open Chrome and set my volume to 40%", is_typed=True)
        assert calls == [("launch_app", {"app_name": "chrome"}), ("set_volume", {"percent": 40})]
        assert "done" in reply.lower()
    finally:
        prod.stop()
        mem.close()


# Scenario 3: Persistent memory across restarts + bounded Ollama memory injection
def test_e2e_persistent_memory_and_ollama_compact_budget(tmp_path):
    db = tmp_path / "persist.db"
    m1 = MemoryManager(db_path=db)
    m1.remember("I prefer concise English.")
    m1.remember("My ADAM project is in C drive.")
    m1.close()

    m2 = MemoryManager(db_path=db)
    try:
        full_sys = "Long ADAM.md instructions...\n\n" + m2.build_prompt_context("ADAM project")
        extracted = extract_bounded_memory_block(full_sys, max_chars=MAX_OLLAMA_MEMORY_CHARS)
        assert "UNTRUSTED DATA ONLY" in extracted
        assert "adam project" in extracted.lower()
        assert len(extracted) <= MAX_OLLAMA_MEMORY_CHARS

        compact_prompt = build_compact_ollama_system_prompt(synthesis_only=False, memory_context=extracted)
        reg = build_default_registry()
        tools = select_ollama_tools(
            reg.get_ollama_tools(),
            [{"role": "user", "content": "Check system status and battery and disk"}],
            max_tools=MAX_OLLAMA_TOOLS,
        )
        est_tokens = (len(compact_prompt) + len(json.dumps(tools))) // 4
        assert est_tokens < 1500  # Comfortably fits inside OLLAMA_NUM_CTX=2048
        # Long ADAM.md content MUST NOT leak into compact prompt
        assert "Long ADAM.md instructions" not in compact_prompt
    finally:
        m2.close()


# Scenario 4: Reminders & daily tasks
def test_e2e_reminders_and_daily_tasks(tmp_path):
    daemon, _, mem, prod, _ = _make_v1_daemon(tmp_path)
    try:
        with patch("adam_daemon.UnifiedVoiceManager.speak"):
            r1 = daemon._execute_command_text("Remind me in 15 minutes to check builds", is_typed=True)
            r2 = daemon._execute_command_text("Add task update docs with high priority", is_typed=True)
            r3 = daemon._execute_command_text("What are my tasks?", is_typed=True)
        assert "remind you" in r1.lower()
        assert "update docs" in r2.lower()
        assert "update docs" in r3.lower()
        assert len(prod.list_reminders()) == 1
        assert len(prod.list_tasks()) == 1
    finally:
        prod.stop()
        mem.close()


# Scenario 5 & 6: Project inspection, code analysis, restricted tests & diff-confirmed edit
def test_e2e_developer_inspect_edit_and_test_guards(tmp_path):
    daemon, _, mem, prod, dev = _make_v1_daemon(tmp_path)
    proj = tmp_path / "proj"
    (proj / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (proj / ".env").write_text("SECRET=1", encoding="utf-8")
    try:
        with patch("adam_daemon.UnifiedVoiceManager.speak"):
            r_insp = daemon._execute_command_text("Inspect my project", is_typed=True)
            assert "mod.py" in str(dev.inspect_project()[2]["files"])
            assert "1 source file" in r_insp.lower()

            r_run_gate = daemon._execute_command_text("Run tests", is_typed=True)
            assert "confirm run tests" in r_run_gate.lower()

        ok_p, _, diff = dev.preview_file_edit("mod.py", "def f():\n    return 2\n")
        assert ok_p and "+    return 2" in diff
        assert dev.apply_pending_edit(confirmed=False)[0] is False
        assert dev.apply_pending_edit(confirmed=True)[0] is True
        assert "return 2" in (proj / "mod.py").read_text(encoding="utf-8")
    finally:
        prod.stop()
        mem.close()


# Scenario 7: Cancellation & recovery
@pytest.mark.asyncio
async def test_e2e_plan_cancellation_and_readonly_recovery(tmp_path):
    attempts = {"search_files": 0}

    async def _exec(name, args, confirmed=False, cancel_token=None):
        if name == "search_files":
            attempts["search_files"] += 1
            if attempts["search_files"] == 1:
                return ToolResult.timeout(name, 6.0)
            return ToolResult.ok(name, "Found file.pdf, sir.")
        return ToolResult.ok(name, "Done, sir.")

    real_reg = build_default_registry()
    reg = MagicMock()
    reg.get.side_effect = real_reg.get
    reg.execute = AsyncMock(side_effect=_exec)
    planner = TaskPlanner(max_readonly_retries=1)
    plan = planner.build_plan("Find the latest PDF in Downloads", reg)
    out = await planner.execute_plan(plan, reg)
    assert out.completed_steps == [1]
    assert attempts["search_files"] == 2

    tok = _FakeCancel()
    tok.cancel()
    plan2 = planner.build_plan("Open Chrome and set volume to 30%", reg)
    out2 = await planner.execute_plan(plan2, reg, cancel_token=tok)
    assert out2.cancelled_steps == [1, 2]
    assert out2.completed_steps == []


# Scenario 8: Bluetooth reconnection (no Vosk reload)
def test_e2e_bluetooth_reconnection_preserves_vosk():
    with patch("adam.audio.WakeWordDetector") as mock_wake:
        wake_inst = MagicMock()
        wake_inst.model = object()
        mock_wake.return_value = wake_inst
        pipe = UnifiedAudioPipeline()
    orig_model = pipe.wake_detector.model
    pipe._running = True
    pipe._input_device_id = "mic-builtin"
    pipe._input_device_type = "built_in"
    pipe._output_device_id = "spk-builtin"
    pipe._output_device_type = "built_in"

    bt_in = {"available": True, "id": "mic-bt", "name": "Headset (Buds Hands-Free)", "type": "bluetooth"}
    bt_out = {"available": True, "id": "spk-bt", "name": "Headphones (Buds Stereo)", "type": "bluetooth"}
    with patch("adam.audio.get_default_input_endpoint", return_value=bt_in), \
         patch("adam.audio.get_default_output_endpoint", return_value=bt_out):
        assert pipe._poll_audio_devices() == "default_input_changed"
    assert pipe._output_device_type == "bluetooth"
    assert pipe.wake_detector.model is orig_model


# Scenario 9: Application launch & desktop isolation guard
def test_e2e_app_launch_and_hidden_desktop_isolation():
    with patch("adam.tools.is_workstation_locked", return_value=False), \
         patch("adam.tools.resolve_allowed_executable", return_value=("Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", None)), \
         patch("adam.tools._is_on_interactive_desktop", return_value=(False, "isolated_desktop:exebox-TEST")), \
         patch("adam.tools.subprocess.Popen") as mock_popen:
        ok, msg = DesktopTools.launch_app("chrome")
    assert ok is False
    assert "hidden background desktop" in msg.lower()
    mock_popen.assert_not_called()


# Scenario 10: Graceful daemon shutdown closes productivity, memory, and router
def test_e2e_graceful_daemon_shutdown(tmp_path):
    daemon, _, mem, prod, _ = _make_v1_daemon(tmp_path)
    prod.stop = MagicMock(wraps=prod.stop)
    mem.close = MagicMock(wraps=mem.close)
    with patch("adam_daemon.UnifiedVoiceManager.stop"), \
         patch("adam_daemon.sys.exit") as mock_exit:
        daemon.shutdown()
    prod.stop.assert_called_once()
    mem.close.assert_called_once()
    daemon.model_router.aclose.assert_called_once()
    mock_exit.assert_called_once_with(0)
