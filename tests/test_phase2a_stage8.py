"""
Phase 2A — Stage 8 Tests: Fallback-Specific Timeout Implementation.
All tests are mocked and completely isolated from the real .env.
Zero live Gemini or Ollama requests.
"""

import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest

import adam.config as adam_config
from adam.config import Settings
import adam_ctl
from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.registry import ToolRegistry
from adam.integrations.results import ToolResult
from adam.model_router import ModelRouter
from adam.models import BaseConversationModel, ProviderFailureError
from adam.voice import CancellationToken


class _RecordingAdapter(BaseConversationModel):
    def __init__(self, name: str = "Fake", configured: bool = True):
        self._name = name
        self._configured = configured
        self.calls: List[Dict[str, Any]] = []
        self.side_effect: Any = None
        self.default_return: Tuple[str, List[Any]] = ("ok, sir.", [])

    @property
    def provider_name(self) -> str:
        return self._name

    def is_configured(self) -> bool:
        return self._configured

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
            "timeout_seconds": timeout_seconds,
            "allow_tools": allow_tools,
            "max_tool_calls": max_tool_calls,
            "existing_results": existing_results,
        })
        if callable(self.side_effect):
            res = self.side_effect(timeout_seconds=timeout_seconds, allow_tools=allow_tools)
            if asyncio.iscoroutine(res):
                return await res
            return res
        if isinstance(self.side_effect, BaseException):
            raise self.side_effect
        return self.default_return


# -----------------------------------------------------------------------------
# 1. Configuration defaults, bounds, invalid values, and safe status (isolated)
# -----------------------------------------------------------------------------

def test_ollama_timeout_config_defaults_clamping_and_safe_status(monkeypatch, tmp_path):
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setattr(adam_config, "ENV_FILE", empty_env)
    orig = Settings.OLLAMA_TIMEOUT_SECONDS
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)

    try:
        Settings.reload()
        assert Settings.OLLAMA_TIMEOUT_SECONDS == 75

        monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "5")
        Settings.reload()
        assert Settings.OLLAMA_TIMEOUT_SECONDS == 15

        monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "999")
        Settings.reload()
        assert Settings.OLLAMA_TIMEOUT_SECONDS == 180

        monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "not_a_number")
        Settings.reload()
        assert Settings.OLLAMA_TIMEOUT_SECONDS == 75

        monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "110")
        Settings.reload()
        assert Settings.OLLAMA_TIMEOUT_SECONDS == 110

        status = Settings.get_safe_status()
        assert status["conversation_model"]["ollama_timeout_seconds"] == 110
        assert "api_key" not in json.dumps(status).lower() or "api_key_configured" in json.dumps(status).lower()
    finally:
        Settings.OLLAMA_TIMEOUT_SECONDS = orig


# -----------------------------------------------------------------------------
# 2. Gemini retains 30s; Ollama receives independent 75s fallback deadline
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_keeps_30s_timeout_and_ollama_skipped():
    clock = {"t": 100.0}
    primary = _RecordingAdapter("Google Gemini")
    fallback = _RecordingAdapter("Ollama Local")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]), \
         patch.object(Settings, "OLLAMA_TIMEOUT_SECONDS", 75):
        text, _ = await router.run_with_tools(
            [{"role": "user", "content": "Hello"}],
            "sys",
            None,
            timeout_seconds=30.0,
        )

    assert text == "ok, sir."
    assert len(primary.calls) == 1
    assert primary.calls[0]["timeout_seconds"] == pytest.approx(30.0)
    assert len(fallback.calls) == 0


@pytest.mark.asyncio
async def test_ollama_receives_75s_when_gemini_in_cooldown():
    clock = {"t": 200.0}
    primary = _RecordingAdapter("Google Gemini")
    fallback = _RecordingAdapter("Ollama Local")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)
    router._record_gemini_failure("daily_quota", apply_cooldown=True)

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]), \
         patch.object(Settings, "OLLAMA_TIMEOUT_SECONDS", 75):
        await router.run_with_tools(
            [{"role": "user", "content": "Status"}],
            "sys",
            None,
            timeout_seconds=30.0,
        )

    assert len(primary.calls) == 0
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["timeout_seconds"] == pytest.approx(75.0)
    assert fallback.calls[0]["allow_tools"] is True


@pytest.mark.asyncio
async def test_ollama_receives_75s_after_gemini_consumes_20s():
    clock = {"t": 300.0}

    def _slow_gemini_fail(**_kwargs):
        clock["t"] += 20.0
        raise ProviderFailureError(
            provider="gemini",
            reason="service_unavailable",
            fallback_eligible=True,
            safe_message="503",
        )

    primary = _RecordingAdapter("Google Gemini")
    primary.side_effect = _slow_gemini_fail
    fallback = _RecordingAdapter("Ollama Local")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]), \
         patch.object(Settings, "OLLAMA_TIMEOUT_SECONDS", 75):
        await router.run_with_tools(
            [{"role": "user", "content": "Question"}],
            "sys",
            None,
            timeout_seconds=30.0,
        )
        status = router.get_status()

    assert primary.calls[0]["timeout_seconds"] == pytest.approx(30.0)
    assert len(fallback.calls) == 1
    # Full independent 75s budget, NOT starved to 10s
    assert fallback.calls[0]["timeout_seconds"] == pytest.approx(75.0)
    assert status["gemini_in_cooldown"] is True
    assert status["last_fallback_reason"] == "service_unavailable"


@pytest.mark.asyncio
async def test_synthesis_only_fallback_gets_independent_timeout_and_no_tools():
    exec_count = {"n": 0}
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="run_once",
        description="Run once",
        args_model=EmptyToolArgs,
        respect_workstation_lock=False,
        handler=lambda _: (exec_count.__setitem__("n", exec_count["n"] + 1), ToolResult.ok("run_once", "Done"))[1],
    ))
    prior = await reg.execute("run_once", {})
    assert exec_count["n"] == 1

    clock = {"t": 400.0}

    def _gemini_fail_after_tool(**_kwargs):
        clock["t"] += 25.0
        raise ProviderFailureError(
            provider="gemini",
            reason="timeout",
            fallback_eligible=True,
            safe_message="timeout",
            executed_results=[prior],
        )

    primary = _RecordingAdapter("Google Gemini")
    primary.side_effect = _gemini_fail_after_tool
    fallback = _RecordingAdapter("Ollama Local")
    fallback.default_return = ("Finished cleanly, sir.", [])
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]), \
         patch.object(Settings, "OLLAMA_TIMEOUT_SECONDS", 75):
        text, _ = await router.run_with_tools(
            [{"role": "user", "content": "Run"}],
            "sys",
            reg,
            timeout_seconds=30.0,
        )

    assert text == "Finished cleanly, sir."
    assert exec_count["n"] == 1
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["timeout_seconds"] == pytest.approx(75.0)
    assert fallback.calls[0]["allow_tools"] is False
    assert fallback.calls[0]["max_tool_calls"] == 0
    assert fallback.calls[0]["existing_results"] == [prior]


@pytest.mark.asyncio
async def test_cancellation_before_fallback_prevents_ollama_invocation():
    tok = CancellationToken()

    def _cancel_on_fail(**_kwargs):
        tok.cancel()
        raise ProviderFailureError(
            provider="gemini",
            reason="rate_limit",
            fallback_eligible=True,
            safe_message="429",
        )

    primary = _RecordingAdapter("Google Gemini")
    primary.side_effect = _cancel_on_fail
    fallback = _RecordingAdapter("Ollama Local")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    with patch.object(Settings, "OLLAMA_TIMEOUT_SECONDS", 75):
        text, results = await router.run_with_tools(
            [{"role": "user", "content": "Hi"}],
            "sys",
            None,
            cancel_token=tok,
            timeout_seconds=30.0,
        )

    assert text == "" and results == []
    assert len(fallback.calls) == 0


# -----------------------------------------------------------------------------
# 3. CLI socket timeouts: ASK=90s, others=25s
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "command,expected_timeout",
    [
        ("ASK Check my system status", 90.0),
        ("ask hello", 90.0),
        ("STATUS", 25.0),
        ("PROBE", 25.0),
        ("MUTE", 25.0),
        ("QUIT", 25.0),
    ],
)
def test_cli_ipc_socket_timeouts(command: str, expected_timeout: float):
    fake_sock = MagicMock()
    fake_sock.__enter__.return_value = fake_sock
    fake_sock.__exit__.return_value = False

    with patch("adam_ctl.socket.socket", return_value=fake_sock), \
         patch("adam_ctl.send_framed_json"), \
         patch("adam_ctl.recv_framed_json", return_value={"status": "ok"}):
        res = adam_ctl.send_ipc_command(command)

    assert res == {"status": "ok"}
    fake_sock.settimeout.assert_called_once_with(expected_timeout)
