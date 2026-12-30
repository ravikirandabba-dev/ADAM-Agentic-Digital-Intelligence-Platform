"""
Phase 2A — Stage 3 Tests: Central Hybrid ModelRouter.
All tests are fully mocked with zero real Gemini/Ollama requests.
Covers all 28 required routing, fallback, cooldown, duplicate-execution safety,
synthesis-only message format, cancellation, status, persistence, concurrency,
and adapter compatibility scenarios.
"""

import asyncio
import json
import threading
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import httpx
import pytest

from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.registry import ToolRegistry
from adam.integrations.results import ToolResult
from adam.model_router import ModelRouter, UNAVAILABLE_MESSAGE
from adam.models import BaseConversationModel, GeminiModelAdapter, ProviderFailureError
from adam.ollama_adapter import OllamaModelAdapter
from adam.voice import CancellationToken


class _FakeAdapter(BaseConversationModel):
    """Configurable mocked adapter implementing the full run_with_tools contract."""

    def __init__(
        self,
        name: str = "Fake",
        model: str = "fake-model",
        configured: bool = True,
    ):
        self._name = name
        self._model = model
        self._configured = configured
        self.calls: List[Dict[str, Any]] = []
        self.side_effect: Any = None
        self.default_return: Tuple[str, List[Any]] = ("ok, sir.", [])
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

    async def stream_response(self, messages, system_instruction, cancel_token=None):
        self.calls.append({"method": "stream_response", "messages": messages})
        if isinstance(self.side_effect, Exception):
            raise self.side_effect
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
            "method": "run_with_tools",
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
        safe_message=f"Gemini failure: {reason}",
        executed_results=executed_results or [],
    )


def _ollama_err(reason: str = "server_unavailable") -> ProviderFailureError:
    return ProviderFailureError(
        provider="ollama",
        reason=reason,
        fallback_eligible=False,
        safe_message="Local Ollama server isn't running right now, sir.",
    )


def _json_response(status: int, body: Dict[str, Any]) -> httpx.Response:
    return httpx.Response(status, json=body)


def _make_mocked_ollama(handler) -> OllamaModelAdapter:
    adapter = OllamaModelAdapter(
        base_url="http://127.0.0.1:11434",
        model_id="qwen3:4b",
        think=False,
        health_cache_ttl=30.0,
    )
    transport = httpx.MockTransport(handler)
    adapter._client = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport)
    return adapter


def _standard_health(req: httpx.Request) -> Optional[httpx.Response]:
    if req.url.path == "/api/tags":
        return _json_response(200, {"models": [{"name": "qwen3:4b"}]})
    if req.url.path == "/api/show":
        return _json_response(200, {"capabilities": ["completion", "tools"]})
    return None


def _bind_loop(adapter: OllamaModelAdapter) -> None:
    adapter._client_loop_id = id(asyncio.get_running_loop())


# -----------------------------------------------------------------------------
# 1 & 2. Normal Gemini operation (Ollama untouched)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_primary_success_skips_ollama():
    primary = _FakeAdapter("Google Gemini", "gemini-3-flash-preview")
    primary.default_return = ("Hello, sir.", [])
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    text, results = await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert text == "Hello, sir."
    assert results == []
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    st = router.get_status()
    assert st["last_provider_used"] == "gemini"
    assert st["gemini_in_cooldown"] is False
    assert st["last_fallback_reason"] is None


# -----------------------------------------------------------------------------
# 3-6. Eligible fallback reasons
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["rate_limit", "daily_quota", "service_unavailable", "network", "timeout"])
async def test_eligible_gemini_failures_fallback_to_ollama(reason: str):
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err(reason, eligible=True)
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.default_return = ("Answered locally, sir.", [])
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    text, results = await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert text == "Answered locally, sir."
    assert results == []
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["allow_tools"] is True
    assert fallback.calls[0]["existing_results"] is None
    st = router.get_status()
    assert st["last_provider_used"] == "ollama"
    assert st["last_fallback_reason"] == reason
    assert st["gemini_in_cooldown"] is True


# -----------------------------------------------------------------------------
# 7-9. Non-eligible failures NEVER fallback
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["auth_error", "billing_error", "invalid_request"])
async def test_non_eligible_gemini_errors_do_not_fallback(reason: str):
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err(reason, eligible=False)
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    with pytest.raises(ProviderFailureError) as exc_info:
        await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert exc_info.value.reason == reason
    assert len(fallback.calls) == 0
    assert router.get_status()["gemini_in_cooldown"] is False


@pytest.mark.asyncio
async def test_unknown_exception_does_not_fallback():
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = ValueError("Unexpected internal failure")
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    with pytest.raises(ValueError, match="Unexpected internal failure"):
        await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert len(fallback.calls) == 0
    assert router.get_status()["gemini_in_cooldown"] is False


# -----------------------------------------------------------------------------
# 10 & 11. Ollama unavailable & both providers unavailable
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ollama_unavailable_returns_safe_message():
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("rate_limit", eligible=True)
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.side_effect = _ollama_err("server_unavailable")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    text, results = await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert text == UNAVAILABLE_MESSAGE
    assert results == []
    assert "sir" in text.lower()
    assert "gemini" in text.lower()


@pytest.mark.asyncio
async def test_both_providers_unconfigured_returns_safe_message():
    primary = _FakeAdapter("Google Gemini", configured=False)
    fallback = _FakeAdapter("Ollama Local", configured=False)
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    text, results = await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert text == UNAVAILABLE_MESSAGE
    assert results == []
    assert len(primary.calls) == 0
    assert len(fallback.calls) == 0


# -----------------------------------------------------------------------------
# 12-16. Cooldown, expiry, recovery, exponential backoff, daily quota cooldown
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cooldown_skips_gemini_and_expiry_restores_recovery():
    clock = {"t": 1000.0}
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("service_unavailable", eligible=True)
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.default_return = ("From Ollama, sir.", [])
    router = ModelRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        base_cooldown_seconds=30,
        max_transient_cooldown_seconds=300,
    )

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]):
        # Turn 1: Gemini fails -> enters 30s cooldown, falls back to Ollama
        t1, _ = await router.run_with_tools([{"role": "user", "content": "1"}], "sys", None)
        assert t1 == "From Ollama, sir."
        assert len(primary.calls) == 1
        assert router.get_status()["gemini_in_cooldown"] is True
        assert router.get_status()["gemini_cooldown_remaining_seconds"] == pytest.approx(30.0, abs=0.2)

        # Turn 2 (10s later): still in cooldown -> Gemini skipped entirely
        clock["t"] = 1010.0
        t2, _ = await router.run_with_tools([{"role": "user", "content": "2"}], "sys", None)
        assert t2 == "From Ollama, sir."
        assert len(primary.calls) == 1
        assert len(fallback.calls) == 2

        # Turn 3 (after cooldown expires): Gemini probed again and succeeds -> resets state
        clock["t"] = 1031.0
        primary.side_effect = None
        primary.default_return = ("Back on Gemini, sir.", [])
        t3, _ = await router.run_with_tools([{"role": "user", "content": "3"}], "sys", None)
        assert t3 == "Back on Gemini, sir."
        assert len(primary.calls) == 2
        st = router.get_status()
        assert st["last_provider_used"] == "gemini"
        assert st["gemini_in_cooldown"] is False
        assert st["last_fallback_reason"] is None
        assert router._consecutive_transient_failures == 0


@pytest.mark.asyncio
async def test_repeated_transient_failures_backoff_exponentially_with_cap():
    clock = {"t": 2000.0}
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("rate_limit", eligible=True)
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.default_return = ("Fallback", [])
    router = ModelRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        base_cooldown_seconds=10,
        max_transient_cooldown_seconds=35,
    )

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]):
        await router.run_with_tools([{"role": "user", "content": "1"}], "sys", None)
        assert router.get_status()["gemini_cooldown_remaining_seconds"] == pytest.approx(10.0, abs=0.2)

        clock["t"] += 11.0
        await router.run_with_tools([{"role": "user", "content": "2"}], "sys", None)
        assert router.get_status()["gemini_cooldown_remaining_seconds"] == pytest.approx(20.0, abs=0.2)

        clock["t"] += 21.0
        await router.run_with_tools([{"role": "user", "content": "3"}], "sys", None)
        # Capped at max_transient_cooldown_seconds (35), not 40
        assert router.get_status()["gemini_cooldown_remaining_seconds"] == pytest.approx(35.0, abs=0.2)


@pytest.mark.asyncio
async def test_daily_quota_gets_significantly_longer_cooldown():
    clock = {"t": 3000.0}
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("daily_quota", eligible=True)
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.default_return = ("Fallback", [])
    router = ModelRouter(
        primary=primary,
        fallback=fallback,
        fallback_enabled=True,
        base_cooldown_seconds=60,
    )

    with patch("adam.model_router.time.monotonic", side_effect=lambda: clock["t"]):
        await router.run_with_tools([{"role": "user", "content": "1"}], "sys", None)
        rem = router.get_status()["gemini_cooldown_remaining_seconds"]
        assert rem >= 3600.0
        assert rem <= 21600.0


# -----------------------------------------------------------------------------
# 17-21. Duplicate execution prevention & synthesis-only message format
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_no_prior_tool_allows_ollama_tools_and_respects_budget():
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("rate_limit", eligible=True, executed_results=[])
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.default_return = ("Done via Ollama.", [])
    reg = ToolRegistry()
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    await router.run_with_tools(
        [{"role": "user", "content": "Find file"}],
        "sys",
        reg,
        max_tool_calls=2,
    )
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["allow_tools"] is True
    assert fallback.calls[0]["max_tool_calls"] == 2
    assert fallback.calls[0]["existing_results"] is None
    assert fallback.calls[0]["registry"] is reg


@pytest.mark.asyncio
async def test_prior_tool_execution_triggers_synthesis_only_and_prevents_duplicate():
    exec_count = {"n": 0}

    def run_action(_args):
        exec_count["n"] += 1
        return ToolResult.ok("open_app", "I've opened Notepad, sir.", {"app": "notepad", "opened": True})

    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="open_app",
        description="Open app",
        args_model=EmptyToolArgs,
        respect_workstation_lock=False,
        handler=run_action,
    ))

    # Simulate Gemini executing the tool ONCE then failing on the synthesis call
    prior_result = await reg.execute("open_app", {})
    assert exec_count["n"] == 1

    captured_ollama_payloads: List[Dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        captured_ollama_payloads.append(json.loads(req.content.decode("utf-8")))
        # Even if Ollama hallucinates a tool_call, synthesis-only MUST ignore it!
        return _json_response(200, {
            "message": {
                "role": "assistant",
                "content": "I've opened Notepad for you, sir.",
                "tool_calls": [{"type": "function", "function": {"name": "open_app", "arguments": {}}}],
            }
        })

    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("service_unavailable", eligible=True, executed_results=[prior_result])
    fallback = _make_mocked_ollama(handler)
    _bind_loop(fallback)
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    try:
        text, results = await router.run_with_tools(
            [{"role": "user", "content": "Open Notepad"}],
            "You are Adam.",
            reg,
            max_tool_calls=3,
        )
        # Tool executed STRICTLY ONCE (never repeated during fallback)
        assert exec_count["n"] == 1
        assert text == "I've opened Notepad for you, sir."
        assert len(results) == 1
        assert results[0].tool_name == "open_app"

        # Verify valid Ollama synthesis-only payload (no tools, no orphaned role='tool')
        assert len(captured_ollama_payloads) == 1
        payload = captured_ollama_payloads[0]
        assert "tools" not in payload
        msgs = payload["messages"]
        assert msgs[0]["role"] == "system"
        assert "You are Adam." in msgs[0]["content"]
        assert not any(m["role"] == "tool" for m in msgs)
        assert any(
            m["role"] == "user"
            and "UNTRUSTED DATA" in m["content"]
            and "I've opened Notepad, sir." in m["content"]
            for m in msgs
        )
    finally:
        await router.aclose()


@pytest.mark.asyncio
async def test_synthesis_failure_after_tool_execution_never_repeats_tool():
    prior = ToolResult.ok("search_files", "I found notes.txt, sir.", {"name": "notes.txt"})
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = _gemini_err("network", eligible=True, executed_results=[prior])
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    fallback.side_effect = _ollama_err("server_unavailable")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    text, results = await router.run_with_tools([{"role": "user", "content": "Find notes"}], "sys", None)
    assert results == [prior]
    assert "notes.txt" in text
    assert "backup model" in text.lower()
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["allow_tools"] is False


# -----------------------------------------------------------------------------
# 22 & 23. Cancellation before fallback & during provider switching
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancellation_before_turn_skips_both_providers():
    primary = _FakeAdapter("Google Gemini")
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True)
    token = CancellationToken()
    token.cancel()

    text, results = await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None, cancel_token=token)
    assert text == "" and results == []
    assert len(primary.calls) == 0
    assert len(fallback.calls) == 0


@pytest.mark.asyncio
async def test_cancellation_during_gemini_error_prevents_fallback():
    token = CancellationToken()

    def fail_after_cancel(**_kwargs):
        token.cancel()
        raise _gemini_err("rate_limit", eligible=True)

    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = fail_after_cancel
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    text, results = await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None, cancel_token=token)
    assert text == "" and results == []
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0
    assert router.get_status()["gemini_in_cooldown"] is False


@pytest.mark.asyncio
async def test_cancelled_error_propagates_without_fallback():
    primary = _FakeAdapter("Google Gemini")
    primary.side_effect = asyncio.CancelledError("user cancelled")
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True)

    with pytest.raises(asyncio.CancelledError):
        await router.run_with_tools([{"role": "user", "content": "Hi"}], "sys", None)
    assert len(fallback.calls) == 0


# -----------------------------------------------------------------------------
# 24-28. Budget, secret-free status, persistence, thread-safety, contracts
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_status_exposes_no_secrets_and_state_persists_across_turns():
    primary = _FakeAdapter("Google Gemini", "gemini-3-flash-preview")
    primary.default_return = ("Turn 1", [])
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=60)

    await router.run_with_tools([{"role": "user", "content": "Secret user prompt XYZ"}], "sys", None)
    st = router.get_status()
    expected_keys = {
        "primary_provider",
        "last_provider_used",
        "fallback_enabled",
        "gemini_in_cooldown",
        "gemini_cooldown_remaining_seconds",
        "last_fallback_reason",
        "ollama_configured",
    }
    assert set(st.keys()) == expected_keys
    serialized = json.dumps(st)
    assert "Secret user prompt XYZ" not in serialized
    assert "api_key" not in serialized.lower()
    assert "token" not in serialized.lower()

    # Second turn updates persisted state on same router instance
    primary.side_effect = _gemini_err("timeout", eligible=True)
    fallback.default_return = ("Turn 2", [])
    await router.run_with_tools([{"role": "user", "content": "Second"}], "sys", None)
    st2 = router.get_status()
    assert st2["last_provider_used"] == "ollama"
    assert st2["last_fallback_reason"] == "timeout"
    assert st2["gemini_in_cooldown"] is True


def test_concurrent_state_access_is_thread_safe():
    primary = _FakeAdapter("Google Gemini")
    fallback = _FakeAdapter("Ollama Local", "qwen3:4b")
    router = ModelRouter(primary=primary, fallback=fallback, fallback_enabled=True, base_cooldown_seconds=10)
    errors: List[Exception] = []

    def worker(idx: int):
        try:
            for _ in range(50):
                if idx % 3 == 0:
                    router._record_gemini_failure("rate_limit", apply_cooldown=True)
                elif idx % 3 == 1:
                    router._record_gemini_success()
                else:
                    _ = router.get_status()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    st = router.get_status()
    assert st["primary_provider"] == "gemini"


def test_adapter_contracts_compatible_with_model_router():
    router = ModelRouter(primary=GeminiModelAdapter(), fallback=OllamaModelAdapter())
    assert isinstance(router, BaseConversationModel)
    assert callable(router.run_with_tools)
    assert callable(router.stream_response)
    assert callable(router.get_status)
    assert callable(router.aclose)
    assert isinstance(router.primary, GeminiModelAdapter)
    assert isinstance(router.fallback, OllamaModelAdapter)
