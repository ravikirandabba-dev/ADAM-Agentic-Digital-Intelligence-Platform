"""
Phase 2A — Stage 1 Tests:
- Ollama tool schema export (ToolSpec.to_ollama_tool & ToolRegistry.get_ollama_tools)
- Structured ProviderFailureError classification & executed tool result preservation
- Hybrid router configuration defaults & validated environment overrides
All external model calls are mocked (ZERO live Gemini API calls).
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from adam.config import Settings
from adam.integrations import (
    EmptyToolArgs,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    build_default_registry,
)
from adam.models import GeminiModelAdapter, ProviderFailureError, _classify_gemini_failure
from adam.voice import CancellationToken


def _fake_resp(text: str = "", function_calls=None):
    parts = []
    if text:
        parts.append(SimpleNamespace(text=text, function_call=None))
    for fc in (function_calls or []):
        parts.append(SimpleNamespace(text=None, function_call=fc))
    content = SimpleNamespace(role="model", parts=parts)
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(candidates=[candidate], text=text, function_calls=function_calls or [])


# -----------------------------------------------------------------------------
# Tasks 1 & 2: Ollama Tool Schema Export & Registry Filtering
# -----------------------------------------------------------------------------

def test_ollama_schema_export_format_and_constraints():
    reg = build_default_registry()
    spec = reg.get("set_volume")
    exported = spec.to_ollama_tool()

    assert exported["type"] == "function"
    fn = exported["function"]
    assert fn["name"] == "set_volume"
    assert isinstance(fn["description"], str) and fn["description"]
    params = fn["parameters"]
    assert params["type"] == "object"
    assert "percent" in params["required"]
    assert params["properties"]["percent"]["type"] == "integer"
    assert params["properties"]["percent"]["minimum"] == 0
    assert params["properties"]["percent"]["maximum"] == 100

    # Must not leak internal permission metadata into model parameters
    for forbidden in ("permission_grant", "requires_confirmation", "risk_level", "read_only"):
        assert forbidden not in fn
        assert forbidden not in params.get("properties", {})

    # Must be JSON serializable
    assert json.loads(json.dumps(exported)) == exported


def test_ollama_export_returns_fresh_dict():
    reg = build_default_registry()
    spec = reg.get("search_files")
    first = spec.to_ollama_tool()
    second = spec.to_ollama_tool()

    assert first == second
    assert first is not second
    assert first["function"]["parameters"] is not second["function"]["parameters"]
    first["function"]["parameters"]["properties"]["mutated"] = True
    assert "mutated" not in second["function"]["parameters"]["properties"]


def test_ollama_registry_excludes_unavailable_tools_and_preserves_gemini_export():
    reg = build_default_registry()
    reg.register(
        ToolSpec(
            name="calendar_list_events",
            description="Unavailable calendar tool",
            connector_id="google_calendar",
            args_model=EmptyToolArgs,
            handler=lambda _: ToolResult.ok("calendar_list_events", "ok"),
        )
    )

    ollama_tools = reg.get_ollama_tools()
    ollama_names = {t["function"]["name"] for t in ollama_tools}
    assert "search_files" in ollama_names
    assert "launch_app" in ollama_names
    assert "calendar_list_events" not in ollama_names

    # Existing Gemini export remains unchanged and aligned
    gemini_tools = reg.get_gemini_tools()
    assert len(gemini_tools) == 1
    gemini_names = {d.name for d in gemini_tools[0].function_declarations}
    assert gemini_names == ollama_names


# -----------------------------------------------------------------------------
# Task 3: Structured ProviderFailureError Classification & Preservation
# -----------------------------------------------------------------------------

def test_provider_failure_error_fields_and_runtime_error_compat():
    raw_secret_exc = RuntimeError("secret key=AIza1234567890abcdefghijklmnop")
    err = ProviderFailureError(
        provider="gemini",
        reason="rate_limit",
        fallback_eligible=True,
        safe_message="Google Gemini rate limit or quota was reached, sir.",
        executed_results=["res1"],
        original_error=raw_secret_exc,
    )
    assert isinstance(err, RuntimeError)
    assert err.provider == "gemini"
    assert err.reason == "rate_limit"
    assert err.fallback_eligible is True
    assert err.executed_results == ["res1"]
    assert err.safe_message == str(err)
    assert "AIza" not in str(err)
    assert err._original_error is raw_secret_exc


@pytest.mark.parametrize("raw_msg,expected_reason,expected_eligible", [
    ("429 Too Many Requests rate limit", "rate_limit", True),
    ("429 RESOURCE_EXHAUSTED You exceeded your current quota GenerateRequestsPerDayPerProjectPerModel-FreeTier", "daily_quota", True),
    ("503 Service Unavailable", "service_unavailable", True),
    ("504 Gateway Timeout", "service_unavailable", True),
    ("Connection reset by peer", "network", True),
    ("request timed out after 20s", "timeout", True),
    ("401 Unauthorized invalid api key", "auth_error", False),
    ("403 Forbidden permission denied", "auth_error", False),
    ("400 Bad Request invalid argument", "invalid_request", False),
    ("404 model not found", "invalid_request", False),
    ("weird unexpected internal sentinel xyz", "unknown", False),
])
def test_classify_gemini_failure(raw_msg, expected_reason, expected_eligible):
    reason, eligible = _classify_gemini_failure(RuntimeError(raw_msg))
    assert reason == expected_reason
    assert eligible is expected_eligible


@pytest.mark.asyncio
async def test_timeout_classification_and_cancellation_not_fallback_eligible(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = build_default_registry()

    # asyncio.TimeoutError becomes fallback-eligible ProviderFailureError(reason="timeout")
    with patch.object(adapter, "_call_genai_sync", side_effect=asyncio.TimeoutError("timed out")):
        with pytest.raises(ProviderFailureError) as exc_info:
            await adapter.run_with_tools([{"role": "user", "content": "Hi"}], "sys", reg, timeout_seconds=5.0)
    assert exc_info.value.reason == "timeout"
    assert exc_info.value.fallback_eligible is True
    assert exc_info.value.executed_results == []

    # Cancellation MUST NOT raise ProviderFailureError
    token = CancellationToken()
    token.cancel()
    text, results = await adapter.run_with_tools(
        [{"role": "user", "content": "Hi"}], "sys", reg, cancel_token=token
    )
    assert text == ""
    assert results == []


@pytest.mark.asyncio
async def test_executed_tool_results_preserved_on_subsequent_provider_failure(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = ToolRegistry()
    exec_count = {"n": 0}

    def _run_once(_):
        exec_count["n"] += 1
        return ToolResult.ok("search_files", "Found QuoteLens_Video_Script.txt", {"file": "QuoteLens_Video_Script.txt"})

    reg.register(
        ToolSpec(
            name="search_files",
            description="Read-only metadata search",
            connector_id="local_desktop",
            args_model=EmptyToolArgs,
            read_only=True,
            respect_workstation_lock=False,
            handler=_run_once,
        )
    )

    call_num = {"n": 0}

    def _fail_after_tool(*_):
        call_num["n"] += 1
        if call_num["n"] == 1:
            return _fake_resp(function_calls=[SimpleNamespace(id="c1", name="search_files", args={})])
        raise RuntimeError("429 RESOURCE_EXHAUSTED You exceeded your current quota per day")

    with patch.object(adapter, "_call_genai_sync", side_effect=_fail_after_tool):
        with pytest.raises(ProviderFailureError) as exc_info:
            await adapter.run_with_tools([{"role": "user", "content": "Find newest txt"}], "sys", reg, timeout_seconds=10.0)

    err = exc_info.value
    assert exec_count["n"] == 1  # Tool was NOT re-executed
    assert err.provider == "gemini"
    assert err.reason == "daily_quota"
    assert err.fallback_eligible is True
    assert len(err.executed_results) == 1
    assert err.executed_results[0].tool_name == "search_files"
    assert err.executed_results[0].data["file"] == "QuoteLens_Video_Script.txt"


@pytest.mark.asyncio
async def test_auth_error_not_fallback_eligible_and_backward_compat(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = build_default_registry()

    with patch.object(adapter, "_call_genai_sync", side_effect=RuntimeError("401 Unauthorized invalid api key")):
        # Existing callers catching RuntimeError continue to work
        with pytest.raises(RuntimeError) as exc_info:
            await adapter.run_with_tools([{"role": "user", "content": "Hi"}], "sys", reg)

    assert isinstance(exc_info.value, ProviderFailureError)
    assert exc_info.value.reason == "auth_error"
    assert exc_info.value.fallback_eligible is False
    assert "AIzaFakeKey" not in str(exc_info.value)


# -----------------------------------------------------------------------------
# Task 4: Configuration Defaults & Validated Overrides
# -----------------------------------------------------------------------------

def test_hybrid_router_config_defaults_and_overrides(monkeypatch, tmp_path):
    import adam.config as adam_config

    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setattr(adam_config, "ENV_FILE", empty_env)

    orig_values = (
        Settings.LLM_FALLBACK_ENABLED,
        Settings.OLLAMA_KEEP_ALIVE,
        Settings.OLLAMA_NUM_CTX,
        Settings.OLLAMA_THINK,
        Settings.GEMINI_COOLDOWN_SECONDS,
    )

    for key in (
        "LLM_FALLBACK_ENABLED",
        "OLLAMA_KEEP_ALIVE",
        "OLLAMA_NUM_CTX",
        "OLLAMA_THINK",
        "GEMINI_COOLDOWN_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)

    try:
        Settings.reload()
        assert Settings.LLM_FALLBACK_ENABLED is True
        assert Settings.OLLAMA_KEEP_ALIVE == "2m"
        assert Settings.OLLAMA_NUM_CTX == 4096
        assert Settings.OLLAMA_THINK is False
        assert Settings.GEMINI_COOLDOWN_SECONDS == 120

        # Valid overrides
        monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
        monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "5m")
        monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
        monkeypatch.setenv("OLLAMA_THINK", "true")
        monkeypatch.setenv("GEMINI_COOLDOWN_SECONDS", "300")
        Settings.reload()
        assert Settings.LLM_FALLBACK_ENABLED is False
        assert Settings.OLLAMA_KEEP_ALIVE == "5m"
        assert Settings.OLLAMA_NUM_CTX == 2048
        assert Settings.OLLAMA_THINK is True
        assert Settings.GEMINI_COOLDOWN_SECONDS == 300

        # Invalid values fall back safely / clamp without crashing
        monkeypatch.setenv("LLM_FALLBACK_ENABLED", "maybe")
        monkeypatch.setenv("OLLAMA_NUM_CTX", "not_an_int")
        monkeypatch.setenv("GEMINI_COOLDOWN_SECONDS", "999999")
        Settings.reload()
        assert Settings.LLM_FALLBACK_ENABLED is True
        assert Settings.OLLAMA_NUM_CTX == 4096
        assert Settings.GEMINI_COOLDOWN_SECONDS == 3600

        safe_status = Settings.get_safe_status()
        assert "fallback_enabled" in safe_status["conversation_model"]
        assert "api_key" not in json.dumps(safe_status).lower() or "api_key_configured" in json.dumps(safe_status).lower()
    finally:
        (
            Settings.LLM_FALLBACK_ENABLED,
            Settings.OLLAMA_KEEP_ALIVE,
            Settings.OLLAMA_NUM_CTX,
            Settings.OLLAMA_THINK,
            Settings.GEMINI_COOLDOWN_SECONDS,
        ) = orig_values
