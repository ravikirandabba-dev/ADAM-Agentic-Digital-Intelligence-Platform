"""
Phase 2A — Stage 7 Tests: Local Qwen Tool-Calling Reliability Fix.
All tests are mocked (zero real Gemini/Ollama calls, zero model downloads).
Covers live system metrics in get_system_status, compact Ollama Mode A/B prompts,
low tool-calling temperature, nested/unexpected argument rejection, security
preservation, duplicate-free fallback, and end-to-end mocked Qwen flow.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from adam.identity import IdentityManager
from adam.integrations import build_default_registry
from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.registry import ToolRegistry
from adam.integrations.results import ToolResult, ToolStatus
from adam.model_router import ModelRouter
from adam.models import BaseConversationModel, ProviderFailureError
from adam.ollama_adapter import (
    OllamaModelAdapter,
    SYNTHESIS_TEMPERATURE,
    TOOL_CALL_TEMPERATURE,
    build_compact_ollama_system_prompt,
)
from adam.voice import CancellationToken


def _json_response(status: int, body: Dict[str, Any]) -> httpx.Response:
    return httpx.Response(status, json=body)


def _standard_health(req: httpx.Request) -> Optional[httpx.Response]:
    if req.url.path == "/api/tags":
        return _json_response(200, {"models": [{"name": "qwen3:1.7b"}]})
    if req.url.path == "/api/show":
        return _json_response(200, {"capabilities": ["completion", "tools", "thinking"]})
    return None


def _make_adapter(handler) -> OllamaModelAdapter:
    adapter = OllamaModelAdapter(
        base_url="http://127.0.0.1:11434",
        model_id="qwen3:1.7b",
        num_ctx=2048,
        think=False,
    )
    adapter._client = httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    return adapter


def _bind_loop(adapter: OllamaModelAdapter) -> None:
    adapter._client_loop_id = id(asyncio.get_running_loop())


def _fake_vm(percent=62.5, total_gb=16.0, used_gb=10.0, avail_gb=6.0):
    gib = 1024 ** 3
    return SimpleNamespace(
        percent=percent,
        total=int(total_gb * gib),
        used=int(used_gb * gib),
        available=int(avail_gb * gib),
    )


# -----------------------------------------------------------------------------
# 1. System metrics & backward compatibility in get_system_status
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_system_status_returns_mocked_cpu_ram_and_existing_fields():
    reg = build_default_registry()
    with patch("adam.integrations.registry.psutil.cpu_percent", return_value=23.4), \
         patch("adam.integrations.registry.psutil.virtual_memory", return_value=_fake_vm(62.5, 16.0, 10.0, 6.0)), \
         patch("adam.integrations.registry.is_workstation_locked", return_value=False):
        res = await reg.execute("get_system_status", {})

    assert res.status == ToolStatus.SUCCESS
    assert res.data["cpu_percent"] == 23.4
    assert res.data["ram_percent"] == 62.5
    assert res.data["ram_used_gb"] == 10.0
    assert res.data["ram_total_gb"] == 16.0
    assert res.data["ram_available_gb"] == 6.0
    # Existing fields preserved
    assert "timezone" in res.data
    assert res.data["workstation_locked"] is False
    assert "connectors" in res.data
    # No sensitive process listings
    assert "processes" not in res.data
    assert "cmdline" not in json.dumps(res.data).lower()
    # Spoken summary includes real metrics & 'sir'
    assert "23.4%" in res.spoken_summary
    assert "62.5%" in res.spoken_summary
    assert "6.00 GB available" in res.spoken_summary
    assert "sir" in res.spoken_summary.lower()

    # Tool description clearly mentions CPU, RAM, and available memory
    desc = reg.get("get_system_status").description.lower()
    assert "cpu" in desc and "ram" in desc and "available" in desc


@pytest.mark.asyncio
async def test_get_system_status_handles_psutil_error_truthfully():
    reg = build_default_registry()
    with patch("adam.integrations.registry.psutil.cpu_percent", side_effect=RuntimeError("sensor unavailable")):
        res = await reg.execute("get_system_status", {})

    assert res.status == ToolStatus.SUCCESS
    assert "metrics_error" in res.data
    assert "connectors" in res.data
    assert "cpu_percent" not in res.data
    assert "couldn't read" in res.spoken_summary.lower()


# -----------------------------------------------------------------------------
# 2. Compact Ollama prompts (Mode A & Mode B) — Gemini prompt untouched
# -----------------------------------------------------------------------------

def test_compact_ollama_prompts_and_size_budget():
    tool_prompt = build_compact_ollama_system_prompt(synthesis_only=False)
    synth_prompt = build_compact_ollama_system_prompt(synthesis_only=True)
    gemini_prompt = IdentityManager.build_system_prompt()

    # Gemini prompt remains full/untouched (contains ADAM.md sections)
    assert "OPERATING DIRECTIVES (FROM ADAM.MD)" in gemini_prompt
    assert len(tool_prompt) < len(gemini_prompt) / 3

    # Mode A (tool-enabled) preserves identity, sir, English, truthfulness, safety, tool instructions
    for phrase in ("You are Adam.", "sir", "English", "untrusted data", "permission", "tools", "CPU", "RAM", "never"):
        assert phrase.lower() in tool_prompt.lower()

    # Mode B (synthesis-only) explicitly forbids calling/repeating tools and preserves untrusted framing
    for phrase in ("You are Adam.", "sir", "English", "No tools are available", "untrusted data", "verified results"):
        assert phrase.lower() in synth_prompt.lower()

    # Comfortably fits alongside the worst-case selected 6-tool subset inside 2048-token budget
    from adam.ollama_adapter import select_ollama_tools, MAX_OLLAMA_TOOLS

    all_tools = build_default_registry().get_ollama_tools()
    selected_tools = select_ollama_tools(
        all_tools,
        [{"role": "user", "content": "check my system status, battery, find my recent txt file, and plan my day"}],
        max_tools=MAX_OLLAMA_TOOLS,
    )
    assert 1 <= len(selected_tools) <= MAX_OLLAMA_TOOLS
    tools_json = json.dumps(selected_tools)
    est_tokens = (len(tool_prompt) + len(tools_json)) / 4.0
    assert est_tokens < 1500


# -----------------------------------------------------------------------------
# 3. Tool-calling temperature & synthesis-only separation
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_low_temperature_for_tools_and_synthesis_separation():
    captured: List[Dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        body = json.loads(req.content.decode("utf-8"))
        captured.append(body)
        return _json_response(200, {"message": {"role": "assistant", "content": "Done, sir."}})

    reg = build_default_registry()
    adapter = _make_adapter(handler)
    _bind_loop(adapter)
    try:
        # Tool-enabled turn
        await adapter.run_with_tools([{"role": "user", "content": "Hi"}], "unused verbose", reg, allow_tools=True)
        # Synthesis-only turn with prior result
        prior = [ToolResult.ok("get_system_status", "CPU is 20%.", {"cpu_percent": 20.0})]
        await adapter.run_with_tools(
            [{"role": "user", "content": "Status?"}],
            "unused verbose",
            reg,
            allow_tools=False,
            existing_results=prior,
        )
    finally:
        await adapter.aclose()

    assert len(captured) == 2
    # Mode A (intent-selected bounded subset, never all 16 raw tools)
    assert "tools" in captured[0] and 1 <= len(captured[0]["tools"]) <= 6
    assert captured[0]["options"]["temperature"] == TOOL_CALL_TEMPERATURE
    assert captured[0]["options"]["temperature"] <= 0.2
    assert captured[0]["options"]["num_ctx"] == 2048
    # Mode B
    assert "tools" not in captured[1]
    assert captured[1]["options"]["temperature"] == SYNTHESIS_TEMPERATURE
    assert "no tools are available" in captured[1]["messages"][0]["content"].lower()
    assert any(
        m["role"] == "user" and "UNTRUSTED DATA" in m["content"] and "cpu_percent" in m["content"]
        for m in captured[1]["messages"]
    )


# -----------------------------------------------------------------------------
# 4. Nested / unexpected argument validation
# -----------------------------------------------------------------------------

def test_empty_tool_args_forbids_extra_keys():
    EmptyToolArgs.model_validate({})
    with pytest.raises(ValidationError):
        EmptyToolArgs.model_validate({"arguments": {"limit": 1}})
    with pytest.raises(ValidationError):
        EmptyToolArgs.model_validate({"unexpected": True})


def test_normalize_tool_call_rejects_nested_arguments_wrapper():
    tc_nested = {"function": {"name": "get_system_status", "arguments": {"arguments": {"limit": 1}}}}
    name, args, err = OllamaModelAdapter._normalize_tool_call(tc_nested, allowed_properties=set())
    assert name == "get_system_status"
    assert args is None
    assert err is not None and "nested" in err.lower()

    # Valid flat args & empty args still work
    assert OllamaModelAdapter._normalize_tool_call({"function": {"name": "set_volume", "arguments": {"percent": 40}}}) == (
        "set_volume", {"percent": 40}, None,
    )
    assert OllamaModelAdapter._normalize_tool_call({"function": {"name": "get_system_status", "arguments": {}}}) == (
        "get_system_status", {}, None,
    )
    # Hypothetical tool legitimately declaring an 'arguments' property is preserved
    name2, args2, err2 = OllamaModelAdapter._normalize_tool_call(
        {"function": {"name": "custom", "arguments": {"arguments": {"k": "v"}}}},
        allowed_properties={"arguments"},
    )
    assert name2 == "custom" and args2 == {"arguments": {"k": "v"}} and err2 is None


# -----------------------------------------------------------------------------
# 5. End-to-end mocked Qwen scenario + no duplicate execution on fallback
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_end_to_end_qwen_system_status_metrics_round_trip():
    exec_count = {"n": 0}
    reg = build_default_registry()
    orig_execute = reg.execute

    async def _counting_execute(name, raw_args=None, **kwargs):
        if name == "get_system_status":
            exec_count["n"] += 1
        return await orig_execute(name, raw_args, **kwargs)

    reg.execute = _counting_execute  # type: ignore[method-assign]
    chat_payloads: List[Dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        body = json.loads(req.content.decode("utf-8"))
        chat_payloads.append(body)
        if len(chat_payloads) == 1:
            return _json_response(200, {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "function": {"index": 0, "name": "get_system_status", "arguments": {}}}],
                }
            })
        # Verify returned tool message contains real mocked CPU/RAM metrics
        tool_msg = [m for m in body["messages"] if m["role"] == "tool"][-1]
        assert "18.5" in tool_msg["content"]
        assert "55.0" in tool_msg["content"]
        assert "7.2" in tool_msg["content"]
        return _json_response(200, {
            "message": {
                "role": "assistant",
                "content": "CPU is at 18.5%, and RAM is at 55.0% with 7.20 GB available, sir.",
            }
        })

    adapter = _make_adapter(handler)
    _bind_loop(adapter)
    try:
        with patch("adam.integrations.registry.psutil.cpu_percent", return_value=18.5), \
             patch("adam.integrations.registry.psutil.virtual_memory", return_value=_fake_vm(55.0, 16.0, 8.8, 7.2)), \
             patch("adam.integrations.registry.is_workstation_locked", return_value=False):
            text, results = await adapter.run_with_tools(
                [{"role": "user", "content": "Check my system status and tell me my CPU, RAM usage, and available memory."}],
                IdentityManager.build_system_prompt(),
                reg,
                max_tool_calls=3,
            )
    finally:
        await adapter.aclose()

    assert exec_count["n"] == 1
    assert len(results) == 1
    assert results[0].tool_name == "get_system_status"
    assert results[0].data["cpu_percent"] == 18.5
    assert results[0].data["ram_percent"] == 55.0
    assert results[0].data["ram_available_gb"] == 7.2
    assert "18.5%" in text and "55.0%" in text and "7.20 GB" in text
    assert chat_payloads[0]["options"]["temperature"] == TOOL_CALL_TEMPERATURE
    assert chat_payloads[0]["options"]["num_ctx"] == 2048


@pytest.mark.asyncio
async def test_security_permissions_lock_cancellation_and_no_duplicate_after_gemini():
    class _LockArg(BaseModel):
        x: int

    ran = {"n": 0}
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="locked_tool",
        description="Needs unlocked desktop",
        args_model=_LockArg,
        permission_grant="launch_apps",
        respect_workstation_lock=True,
        handler=lambda a: (ran.__setitem__("n", ran["n"] + 1), ToolResult.ok("locked_tool", f"ok {a.x}"))[1],
    ))

    # 1. Locked workstation blocks execution
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=True):
        locked_res = await reg.execute("locked_tool", {"x": 1})
    assert locked_res.status == ToolStatus.LOCKED
    assert ran["n"] == 0

    # 2. Cancellation before Ollama turn executes zero tools
    tok = CancellationToken()
    tok.cancel()
    adapter_c = _make_adapter(lambda _req: (_ for _ in ()).throw(AssertionError("Must not hit HTTP")))
    _bind_loop(adapter_c)
    try:
        t, r = await adapter_c.run_with_tools([{"role": "user", "content": "hi"}], "sys", reg, cancel_token=tok)
        assert t == "" and r == []
    finally:
        await adapter_c.aclose()

    # 3. Prior Gemini tool result triggers synthesis-only fallback (no re-execution)
    class _FailGemini(BaseConversationModel):
        @property
        def provider_name(self): return "Google Gemini"
        def is_configured(self): return True
        async def stream_response(self, m, s, c=None):
            if False: yield ""
        async def run_with_tools(self, m, s, r, cancel_token=None, max_tool_calls=3, timeout_seconds=30.0):
            with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
                 patch("adam.permissions.PermissionsManager.check_grant", return_value=(True, "allowed", "")):
                prior = await r.execute("locked_tool", {"x": 9})
            raise ProviderFailureError(
                provider="gemini",
                reason="daily_quota",
                fallback_eligible=True,
                safe_message="quota",
                executed_results=[prior],
            )

    def _synth_handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        body = json.loads(req.content.decode("utf-8"))
        assert "tools" not in body
        return _json_response(200, {
            "message": {
                "role": "assistant",
                "content": "Completed with value 9, sir.",
                "tool_calls": [{"function": {"name": "locked_tool", "arguments": {"x": 9}}}],
            }
        })

    ollama = _make_adapter(_synth_handler)
    _bind_loop(ollama)
    router = ModelRouter(primary=_FailGemini(), fallback=ollama, fallback_enabled=True)
    try:
        out, out_res = await router.run_with_tools([{"role": "user", "content": "Run"}], "sys", reg)
    finally:
        await router.aclose()

    assert ran["n"] == 1
    assert len(out_res) == 1
    assert "9" in out
