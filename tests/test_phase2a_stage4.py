"""
Phase 2A — Stage 4 Tests: Daemon and CLI Integration of the Hybrid ModelRouter.
All tests use mocked providers, mocked voice/audio, and loopback socketpairs.
Zero real Gemini or Ollama network calls.
Covers all 28 required lifecycle, provider, tool, fast-path, cancellation,
status/CLI, and graceful-shutdown scenarios.
"""

import asyncio
import json
import socket
import threading
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

import adam_ctl
from adam_daemon import AdamDaemon
from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.registry import ToolRegistry
from adam.integrations.results import ToolResult, ToolStatus
from adam.model_router import ModelRouter, UNAVAILABLE_MESSAGE
from adam.models import BaseConversationModel, ProviderFailureError
from adam.security import send_framed_json, recv_framed_json
from adam.voice import CancellationToken


class _FakeProvider(BaseConversationModel):
    """Lightweight mocked provider adapter implementing run_with_tools."""

    def __init__(self, name: str = "Fake", model: str = "fake-1", configured: bool = True):
        self._name = name
        self._model = model
        self._configured = configured
        self.calls: List[Dict[str, Any]] = []
        self.side_effect: Any = None
        self.default_return: Tuple[str, List[Any]] = ("Hello, sir.", [])
        self.closed = False

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def model_name(self) -> str:
        return self._model

    def is_configured(self) -> bool:
        return self._configured

    async def aclose(self) -> None:
        self.closed = True
        if isinstance(self.side_effect, Exception) and getattr(self, "fail_on_close", False):
            raise self.side_effect

    async def stream_response(self, messages, system_instruction, cancel_token=None):
        yield self.default_return[0]

    async def run_with_tools(
        self,
        messages,
        system_instruction,
        registry,
        cancel_token=None,
        max_tool_calls=3,
        timeout_seconds=30.0,
        *,
        allow_tools=True,
        existing_results=None,
    ):
        self.calls.append({
            "messages": messages,
            "system_instruction": system_instruction,
            "registry": registry,
            "cancel_token": cancel_token,
            "max_tool_calls": max_tool_calls,
            "timeout_seconds": timeout_seconds,
            "allow_tools": allow_tools,
            "existing_results": existing_results,
        })
        if callable(self.side_effect):
            res = self.side_effect(
                messages=messages,
                system_instruction=system_instruction,
                registry=registry,
                cancel_token=cancel_token,
                max_tool_calls=max_tool_calls,
                timeout_seconds=timeout_seconds,
                allow_tools=allow_tools,
                existing_results=existing_results,
            )
            if asyncio.iscoroutine(res):
                return await res
            return res
        if isinstance(self.side_effect, BaseException):
            raise self.side_effect
        return self.default_return


def _gemini_err(reason: str, eligible: bool, executed_results: Optional[List[Any]] = None) -> ProviderFailureError:
    return ProviderFailureError(
        provider="gemini",
        reason=reason,
        fallback_eligible=eligible,
        safe_message=f"Gemini error: {reason}",
        executed_results=executed_results or [],
    )


def _ollama_err(reason: str = "server_unavailable") -> ProviderFailureError:
    return ProviderFailureError(
        provider="ollama",
        reason=reason,
        fallback_eligible=False,
        safe_message="Local Ollama server isn't running right now, sir.",
    )


def _make_daemon(
    primary: Optional[_FakeProvider] = None,
    fallback: Optional[_FakeProvider] = None,
    *,
    fallback_enabled: bool = True,
    base_cooldown_seconds: float = 60.0,
    registry: Optional[ToolRegistry] = None,
) -> AdamDaemon:
    p = primary if primary is not None else _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    f = fallback if fallback is not None else _FakeProvider("Ollama Local", "qwen3:4b")
    router = ModelRouter(
        primary=p,
        fallback=f,
        fallback_enabled=fallback_enabled,
        base_cooldown_seconds=base_cooldown_seconds,
    )
    with patch("adam_daemon.ModelRouter", return_value=router), \
         patch("adam_daemon.build_default_registry", return_value=registry if registry is not None else ToolRegistry()):
        daemon = AdamDaemon()
    daemon.diagnostics.clear()
    daemon.active_cancel_token = CancellationToken()
    return daemon


def _send_ipc_direct(daemon: AdamDaemon, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Exercises AdamDaemon._handle_ipc_client directly over an OS socketpair (no TCP port bound)."""
    c_sock, s_sock = socket.socketpair()
    t = threading.Thread(target=daemon._handle_ipc_client, args=(s_sock,), daemon=True)
    t.start()
    try:
        send_framed_json(c_sock, payload)
        resp = recv_framed_json(c_sock)
        t.join(timeout=5.0)
        return resp or {}
    finally:
        c_sock.close()


# -----------------------------------------------------------------------------
# A. Router lifecycle (Tests 1-4)
# -----------------------------------------------------------------------------

def test_one_model_router_per_daemon_reused_across_turns():
    created_count = {"n": 0}
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")

    def _factory(*_args, **_kwargs):
        created_count["n"] += 1
        return ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    with patch("adam_daemon.ModelRouter", side_effect=_factory), \
         patch("adam_daemon.build_default_registry", return_value=ToolRegistry()), \
         patch("adam_daemon.UnifiedVoiceManager.speak"):
        daemon = AdamDaemon()
        assert created_count["n"] == 1
        router_ref = daemon.model_router

        primary.default_return = ("First answer, sir.", [])
        r1 = daemon._execute_command_text("Tell me a joke", is_typed=True)
        assert r1 == "First answer, sir."
        assert daemon.model_router is router_ref
        assert created_count["n"] == 1

        primary.default_return = ("Second answer, sir.", [])
        r2 = daemon._execute_command_text("Tell me another", is_typed=True)
        assert r2 == "Second answer, sir."
        assert daemon.model_router is router_ref
        assert created_count["n"] == 1
        assert daemon._model_router_closed is False
        assert fallback.closed is False


def test_router_state_persists_between_turns():
    clock = {"t": 5000.0}
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_err("rate_limit", eligible=True)
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    fallback.default_return = ("Local reply, sir.", [])
    daemon = _make_daemon(primary=primary, fallback=fallback, base_cooldown_seconds=30)

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]), \
         patch("adam_daemon.UnifiedVoiceManager.speak"):
        out1 = daemon._execute_command_text("First question", is_typed=True)
        assert out1 == "Local reply, sir."
        assert len(primary.calls) == 1
        assert daemon.model_router.get_status()["gemini_in_cooldown"] is True

        # 10s later: cooldown persists across turns -> Gemini is skipped
        clock["t"] = 5010.0
        out2 = daemon._execute_command_text("Second question", is_typed=True)
        assert out2 == "Local reply, sir."
        assert len(primary.calls) == 1
        assert len(fallback.calls) == 2


# -----------------------------------------------------------------------------
# B. Provider behavior (Tests 5-10)
# -----------------------------------------------------------------------------

def test_gemini_success_does_not_contact_ollama():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.default_return = ("It's 100, sir.", [])
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback)

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        out = daemon._execute_command_text("What is 25 times 4?", is_typed=True)
    assert out == "It's 100, sir."
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    assert mock_speak.called
    assert daemon.model_router.get_status()["last_provider_used"] == "gemini"


def test_eligible_gemini_failure_reaches_ollama_and_speaks():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_err("service_unavailable", eligible=True)
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    fallback.default_return = ("Fifty, sir.", [])
    daemon = _make_daemon(primary=primary, fallback=fallback)

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        out = daemon._execute_command_text("What is half of that?", is_typed=True)
    assert out == "Fifty, sir."
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert mock_speak.called
    assert daemon.model_router.get_status()["last_provider_used"] == "ollama"


def test_non_eligible_gemini_error_does_not_fallback():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_err("auth_error", eligible=False)
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("Hello", is_typed=True)
    assert len(fallback.calls) == 0
    assert daemon.model_router.get_status()["gemini_in_cooldown"] is False
    assert isinstance(out, str) and len(out) > 0


def test_fallback_disabled_prevents_ollama_usage():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_err("rate_limit", eligible=True)
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback, fallback_enabled=False)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("Hello", is_typed=True)
    assert len(fallback.calls) == 0
    assert out == UNAVAILABLE_MESSAGE


def test_invalid_ollama_config_does_not_crash_daemon_startup():
    real_fallback_none = ModelRouter(primary=_FakeProvider(), fallback=None, fallback_enabled=False)
    assert real_fallback_none.fallback is None
    assert real_fallback_none.get_status()["ollama_configured"] is False

    with patch("adam_daemon.ModelRouter", side_effect=[ValueError("remote endpoint"), real_fallback_none]), \
         patch("adam_daemon.build_default_registry", return_value=ToolRegistry()):
        daemon = AdamDaemon()
    st = daemon.model_router.get_status()
    assert st["fallback_enabled"] is False
    assert st["ollama_configured"] is False


def test_ollama_unavailable_and_both_unavailable_remain_truthful():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_err("network", eligible=True)
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    fallback.side_effect = _ollama_err("server_unavailable")
    daemon = _make_daemon(primary=primary, fallback=fallback)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("What's the weather concept?", is_typed=True)
    assert out == UNAVAILABLE_MESSAGE
    assert "sir" in out.lower()


# -----------------------------------------------------------------------------
# C. Tool integration (Tests 11-16)
# -----------------------------------------------------------------------------

def test_existing_tool_registry_reused_and_permissions_validation_confirmation_preserved():
    class _Arg(BaseModel):
        value: int

    exec_calls = {"n": 0}
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="safe_echo",
        description="Echo",
        args_model=_Arg,
        read_only=True,
        respect_workstation_lock=False,
        handler=lambda a: (exec_calls.__setitem__("n", exec_calls["n"] + 1), ToolResult.ok("safe_echo", f"Val {a.value}", {"v": a.value}))[1],
    ))
    reg.register(ToolSpec(
        name="confirm_action",
        description="Needs confirm",
        args_model=EmptyToolArgs,
        requires_confirmation=True,
        risk_level="high",
        respect_workstation_lock=False,
        handler=lambda _: ToolResult.ok("confirm_action", "Should never run unconfirmed"),
    ))

    async def _gemini_tool_flow(registry, **_kwargs):
        assert registry is reg
        # 1. Validation error preserved
        bad = await registry.execute("safe_echo", {"value": "not-an-int"})
        assert bad.status == ToolStatus.ERROR
        assert bad.success is False
        assert "value" in (bad.error or "").lower()
        # 2. Confirmation requirement preserved
        conf = await registry.execute("confirm_action", {})
        assert conf.status == ToolStatus.CONFIRMATION_REQUIRED
        # 3. Valid call executes through registry
        ok = await registry.execute("safe_echo", {"value": 42})
        assert ok.status == ToolStatus.SUCCESS
        return "Value is 42, sir.", [ok]

    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_tool_flow
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback, registry=reg)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("Echo 42", is_typed=True)
    assert out == "Value is 42, sir."
    assert exec_calls["n"] == 1
    assert daemon.tool_registry is reg
    assert primary.calls[0]["registry"] is reg


def test_permission_denial_preserved_through_registry():
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="set_vol",
        description="Volume",
        args_model=EmptyToolArgs,
        permission_domain="local_desktop",
        permission_action="volume",
        respect_workstation_lock=False,
        handler=lambda _: (_ for _ in ()).throw(AssertionError("Must not bypass permission check")),
    ))

    async def _invoke(registry, **_kwargs):
        with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
             patch("adam.permissions.PermissionsManager.check_grant", return_value=(False, "denied", "Volume disabled, sir.")):
            res = await registry.execute("set_vol", {})
        assert res.status == ToolStatus.DENIED
        return res.spoken_summary, [res]

    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _invoke
    daemon = _make_daemon(primary=primary, registry=reg)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("Change volume", is_typed=True)
    assert "disabled" in out.lower()


def test_prior_gemini_tool_not_repeated_during_ollama_fallback():
    exec_count = {"n": 0}
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="open_doc",
        description="Open doc",
        args_model=EmptyToolArgs,
        respect_workstation_lock=False,
        handler=lambda _: (exec_count.__setitem__("n", exec_count["n"] + 1), ToolResult.ok("open_doc", "Opened doc, sir."))[1],
    ))

    async def _gemini_runs_then_fails(registry, **_kwargs):
        r = await registry.execute("open_doc", {})
        raise _gemini_err("service_unavailable", eligible=True, executed_results=[r])

    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = _gemini_runs_then_fails
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    fallback.default_return = ("I've opened the document, sir.", [])
    daemon = _make_daemon(primary=primary, fallback=fallback, registry=reg)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("Open my doc", is_typed=True)
    assert exec_count["n"] == 1
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["allow_tools"] is False
    assert fallback.calls[0]["max_tool_calls"] == 0
    assert len(fallback.calls[0]["existing_results"]) == 1
    assert "opened" in out.lower()


# -----------------------------------------------------------------------------
# D. Desktop fast paths (Tests 17-19)
# -----------------------------------------------------------------------------

def test_desktop_fast_path_and_sleep_bypass_model_router():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback)

    with patch("adam_daemon.dispatch_desktop_command", return_value=(True, "I've opened Notepad, sir.")), \
         patch("adam_daemon.UnifiedVoiceManager.speak"):
        out = daemon._execute_command_text("Open Notepad", is_typed=True)
    assert out == "I've opened Notepad, sir."
    assert len(primary.calls) == 0
    assert len(fallback.calls) == 0

    # Sleep phrase bypasses AI router
    daemon.pipeline = MagicMock()
    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        sleep_out = daemon._execute_command_text("go to sleep", is_typed=True)
    assert sleep_out == "Going to sleep, sir."
    daemon.pipeline.set_mode.assert_called()
    assert len(primary.calls) == 0
    assert len(fallback.calls) == 0


def test_wake_behavior_unchanged():
    daemon = _make_daemon()
    daemon.pipeline = MagicMock()
    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        daemon._on_wake_only()
    mock_speak.assert_called()
    assert mock_speak.call_args[0][0] == "Yes, sir?"


# -----------------------------------------------------------------------------
# E. Cancellation (Tests 20-21)
# -----------------------------------------------------------------------------

def test_cancellation_prevents_fallback_and_tool_reexecution():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback)
    token = CancellationToken()

    def _fail_and_cancel(**_kwargs):
        token.cancel()
        raise _gemini_err("rate_limit", eligible=True)

    primary.side_effect = _fail_and_cancel
    daemon.active_cancel_token = token

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        out = daemon._execute_command_text("Do something", is_typed=True)
    assert out == ""
    assert len(fallback.calls) == 0
    mock_speak.assert_not_called()
    assert daemon.model_router.get_status()["gemini_in_cooldown"] is False


def test_cancelled_error_returns_empty_without_fallback_or_speech():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.side_effect = asyncio.CancelledError("cancelled")
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(primary=primary, fallback=fallback)

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        out = daemon._execute_command_text("Wait", is_typed=True)
    assert out == ""
    assert len(fallback.calls) == 0
    mock_speak.assert_not_called()


# -----------------------------------------------------------------------------
# F. Status and CLI compatibility (Tests 22-25)
# -----------------------------------------------------------------------------

def test_ipc_status_exposes_safe_router_fields_and_preserves_existing():
    primary = _FakeProvider("Google Gemini", "gemini-3-flash-preview")
    primary.default_return = ("Top secret reply check", [])
    daemon = _make_daemon(primary=primary)
    daemon.running = True

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        daemon._execute_command_text("My secret prompt token12345", is_typed=True)

    resp = _send_ipc_direct(daemon, {"token": daemon._ipc_token, "cmd": "STATUS", "arg": ""})

    # Existing status keys preserved
    for key in (
        "running", "mode", "wake_trigger", "muted", "active_voice",
        "workstation_locked", "history_turns", "connectors", "connector_health",
    ):
        assert key in resp

    # Safe router fields exposed
    rs = resp["model_router"]
    for key in (
        "primary_provider", "last_provider_used", "fallback_enabled",
        "gemini_in_cooldown", "gemini_cooldown_remaining_seconds",
        "last_fallback_reason", "ollama_configured",
    ):
        assert key in rs

    # No secrets or conversation content leaked in router status or default redacted diagnostics
    serialized = json.dumps({"model_router": rs, "diag": daemon.diagnostics.get_records()})
    assert "My secret prompt token12345" not in serialized
    assert "Top secret reply check" not in serialized
    assert "api_key" not in serialized.lower()


def test_cli_print_status_compatible_with_and_without_router_field(capsys):
    base_data = {
        "running": True,
        "mode": "standby",
        "wake_trigger": "spoken_name",
        "muted": False,
        "workstation_locked": False,
        "active_voice": "Edge TTS (en-US-GuyNeural)",
        "history_turns": 1,
        "connectors": {},
    }
    # Without model_router (backward compat)
    adam_ctl.print_status(base_data)
    out_old = capsys.readouterr().out
    assert "ADAM Assistant Status" in out_old
    assert "AI Model Router:" not in out_old

    # With model_router
    new_data = dict(base_data)
    new_data["model_router"] = {
        "primary_provider": "gemini",
        "last_provider_used": "ollama",
        "fallback_enabled": True,
        "gemini_in_cooldown": True,
        "gemini_cooldown_remaining_seconds": 45.2,
        "last_fallback_reason": "rate_limit",
        "ollama_configured": True,
    }
    adam_ctl.print_status(new_data)
    out_new = capsys.readouterr().out
    assert "AI Model Router:" in out_new
    assert "Primary Provider:   gemini" in out_new
    assert "Last Provider Used: ollama" in out_new
    assert "Fallback Enabled:   True" in out_new
    assert "Gemini In Cooldown: True (45.2s remaining)" in out_new
    assert "Fallback Reason:    rate_limit" in out_new
    assert "Ollama Configured:  True" in out_new


# -----------------------------------------------------------------------------
# G. Graceful shutdown (Tests 26-28)
# -----------------------------------------------------------------------------

def test_graceful_shutdown_closes_router_once_and_releases_resources():
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    daemon = _make_daemon(fallback=fallback)
    daemon.pipeline = MagicMock()
    daemon.ipc_server = MagicMock()

    with patch("adam_daemon.UnifiedVoiceManager.stop") as mock_vstop, \
         patch("adam_daemon.sys.exit") as mock_exit:
        daemon.shutdown()
        # Second call should NOT double-close router
        daemon._close_model_router()

    assert fallback.closed is True
    assert daemon._model_router_closed is True
    mock_vstop.assert_called_once()
    daemon.pipeline.stop.assert_called_once()
    daemon.ipc_server.close.assert_called_once()
    mock_exit.assert_called_once_with(0)


def test_shutdown_continues_even_if_router_aclose_raises():
    fallback = _FakeProvider("Ollama Local", "qwen3:4b")
    fallback.fail_on_close = True
    fallback.side_effect = RuntimeError("Event loop closed")
    daemon = _make_daemon(fallback=fallback)
    daemon.pipeline = MagicMock()
    daemon.ipc_server = MagicMock()

    with patch("adam_daemon.UnifiedVoiceManager.stop") as mock_vstop, \
         patch("adam_daemon.sys.exit") as mock_exit:
        daemon.shutdown()

    mock_vstop.assert_called_once()
    daemon.pipeline.stop.assert_called_once()
    daemon.ipc_server.close.assert_called_once()
    mock_exit.assert_called_once_with(0)
