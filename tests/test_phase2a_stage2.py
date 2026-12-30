"""
Phase 2A — Stage 2 Tests: OllamaModelAdapter (fully mocked, ZERO real network calls).
Also includes Stage 1 billing/quota classification regression tests.
"""

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest

from adam.integrations import (
    EmptyToolArgs,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ToolStatus,
    build_default_registry,
)
from adam.models import ProviderFailureError, _classify_gemini_failure
from adam.ollama_adapter import OllamaModelAdapter, strip_thinking_tags, validate_loopback_url
from adam.voice import CancellationToken


def _json_response(status_code: int, body: dict) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=body)


def _mock_transport(handler):
    return httpx.MockTransport(handler)


def _make_adapter_with_transport(handler, *, model_id="qwen3:4b", think=False, keep_alive="2m", num_ctx=4096, ttl=30.0):
    adapter = OllamaModelAdapter(
        base_url="http://127.0.0.1:11434",
        model_id=model_id,
        keep_alive=keep_alive,
        num_ctx=num_ctx,
        think=think,
        health_cache_ttl=ttl,
    )
    client = httpx.AsyncClient(base_url=adapter.base_url, transport=_mock_transport(handler))
    adapter._client = client
    return adapter


def _bind_loop(adapter: OllamaModelAdapter):
    adapter._client_loop_id = id(asyncio.get_running_loop())


# -----------------------------------------------------------------------------
# 1 & 2. Loopback endpoint validation & remote host rejection
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://localhost:11434",
    "http://127.0.0.1:11434",
    "http://[::1]:11434",
    "https://127.0.0.1:11434",
])
def test_loopback_endpoint_allowed(url):
    validated = validate_loopback_url(url)
    assert validated.startswith("http")


@pytest.mark.parametrize("bad_url", [
    "https://api.example.com",
    "http://192.168.1.50:11434",
    "http://0.0.0.0:11434",
    "ftp://127.0.0.1:11434",
    "http://user:pass@127.0.0.1:11434",
    "",
])
def test_remote_or_unsafe_endpoint_rejected(bad_url):
    with pytest.raises(ProviderFailureError) as exc_info:
        validate_loopback_url(bad_url)
    assert exc_info.value.reason == "invalid_endpoint"
    assert exc_info.value.fallback_eligible is False


# -----------------------------------------------------------------------------
# 3-7. Health checks (/api/tags & /api/show capability probing + cache)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_health_success_and_capability_cache():
    calls = {"tags": 0, "show": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            calls["tags"] += 1
            return _json_response(200, {"models": [{"name": "qwen3:4b"}]})
        if req.url.path == "/api/show":
            calls["show"] += 1
            return _json_response(200, {"capabilities": ["completion", "tools", "thinking"]})
        raise AssertionError(f"Unexpected path {req.url.path}")

    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        ok, reason, _ = await adapter.check_health(require_tools=True)
        assert ok is True and reason == "ready"
        # Second call hits 30s cache
        ok2, reason2, _ = await adapter.check_health(require_tools=True)
        assert ok2 is True and reason2 == "ready"
        assert calls["tags"] == 1 and calls["show"] == 1
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_health_server_unavailable():
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        ok, reason, msg = await adapter.check_health()
        assert ok is False
        assert reason == "server_unavailable"
        assert "not" in msg.lower() or "isn't" in msg.lower()
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_health_model_missing():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return _json_response(200, {"models": [{"name": "other-model:1b"}]})
        raise AssertionError("Should not call /api/show when model missing")

    adapter = _make_adapter_with_transport(handler, model_id="qwen3:4b")
    _bind_loop(adapter)
    try:
        ok, reason, msg = await adapter.check_health()
        assert ok is False
        assert reason == "model_missing"
        assert "qwen3:4b" in msg
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_health_model_without_tool_support():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return _json_response(200, {"models": [{"name": "qwen3:4b"}]})
        if req.url.path == "/api/show":
            return _json_response(200, {"capabilities": ["completion"]})
        raise AssertionError("unexpected")

    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        ok, reason, _ = await adapter.check_health(require_tools=True)
        assert ok is False
        assert reason == "unsupported_tools"
        # Still allowed for synthesis-only mode!
        ok_no_tools, reason_nt, _ = await adapter.check_health(require_tools=False)
        assert ok_no_tools is True and reason_nt == "ready"
    finally:
        await adapter.aclose()


# -----------------------------------------------------------------------------
# 8-15. Chat, Native Tool Calling, Validation, Permissions, Dedup, Bounds
# -----------------------------------------------------------------------------

def _standard_health(req: httpx.Request):
    if req.url.path == "/api/tags":
        return _json_response(200, {"models": [{"name": "qwen3:4b"}]})
    if req.url.path == "/api/show":
        return _json_response(200, {"capabilities": ["completion", "tools", "thinking"]})
    return None


@pytest.mark.asyncio
async def test_normal_text_response_and_thinking_disabled_and_stripped():
    captured_payloads = []

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        captured_payloads.append(json.loads(req.content.decode("utf-8")))
        return _json_response(200, {
            "message": {
                "role": "assistant",
                "content": "<think>Let me calculate 2+2 quietly.</think>That's four, sir.",
            }
        })

    adapter = _make_adapter_with_transport(handler, think=False, keep_alive="2m", num_ctx=4096)
    _bind_loop(adapter)
    reg = build_default_registry()
    try:
        text, results = await adapter.run_with_tools([{"role": "user", "content": "2+2?"}], "Be concise.", reg)
        assert text == "That's four, sir."
        assert results == []
        p = captured_payloads[0]
        assert p["think"] is False
        assert p["keep_alive"] == "2m"
        assert p["options"]["num_ctx"] == 4096
        assert p["messages"][0]["role"] == "system"
        assert "You are Adam." in p["messages"][0]["content"]
        assert "sir" in p["messages"][0]["content"].lower()
        assert 1 <= len(p["tools"]) <= 6
    finally:
        await adapter.aclose()


def test_strip_thinking_tags_handles_closed_and_unclosed():
    assert strip_thinking_tags("<think>secret</think>Hello sir.") == "Hello sir."
    assert strip_thinking_tags("Hello <think>truncated...") == "Hello"
    assert strip_thinking_tags("Plain reply.") == "Plain reply."


@pytest.mark.asyncio
async def test_native_ollama_tool_call_and_multi_round_registry_execution():
    chat_calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        body = json.loads(req.content.decode("utf-8"))
        chat_calls.append(body)
        if len(chat_calls) == 1:
            return _json_response(200, {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": "step_a", "arguments": {}}}],
                }
            })
        if len(chat_calls) == 2:
            return _json_response(200, {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": "step_b", "arguments": {}}}],
                }
            })
        return _json_response(200, {
            "message": {"role": "assistant", "content": "Finished both steps, sir."}
        })

    reg = ToolRegistry()
    reg.register(ToolSpec(name="step_a", description="A", args_model=EmptyToolArgs, read_only=True, respect_workstation_lock=False, handler=lambda _: ToolResult.ok("step_a", "A done", {"a": 1})))
    reg.register(ToolSpec(name="step_b", description="B", args_model=EmptyToolArgs, read_only=True, respect_workstation_lock=False, handler=lambda _: ToolResult.ok("step_b", "B done", {"b": 2})))

    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        text, results = await adapter.run_with_tools([{"role": "user", "content": "Run A then B"}], "sys", reg, max_tool_calls=3)
        assert [r.tool_name for r in results] == ["step_a", "step_b"]
        assert text == "Finished both steps, sir."
        assert chat_calls[1]["messages"][-1]["role"] == "tool"
        assert chat_calls[1]["messages"][-1]["tool_name"] == "step_a"
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_permission_denial_and_invalid_args_routed_through_registry():
    chat_calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        body = json.loads(req.content.decode("utf-8"))
        chat_calls.append(body)
        if len(chat_calls) == 1:
            return _json_response(200, {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "set_volume", "arguments": {"percent": 999}}},
                        {"type": "function", "function": {"name": "launch_app", "arguments": "not-json"}},
                    ],
                }
            })
        return _json_response(200, {"message": {"role": "assistant", "content": "I couldn't do that, sir."}})

    reg = build_default_registry()
    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
             patch("adam.permissions.PermissionsManager.check_grant", return_value=(False, "denied", "Volume disabled, sir.")):
            text, results = await adapter.run_with_tools([{"role": "user", "content": "Turn up"}], "sys", reg, max_tool_calls=3)
        assert text == "I couldn't do that, sir."
        assert results[0].status == ToolStatus.DENIED
        tool_msgs = [m for m in chat_calls[1]["messages"] if m["role"] == "tool"]
        assert len(tool_msgs) == 2
        assert "denied" in tool_msgs[0]["content"]
        assert "error" in tool_msgs[1]["content"]
    finally:
        await adapter.aclose()


@pytest.mark.asyncio
async def test_max_tool_call_limit_and_duplicate_prevention():
    from pydantic import BaseModel

    class _Arg(BaseModel):
        n: int

    execs = {"n": 0}
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="counter",
        description="Count",
        args_model=_Arg,
        read_only=True,
        respect_workstation_lock=False,
        handler=lambda a: (execs.__setitem__("n", execs["n"] + 1), ToolResult.ok("counter", f"n={a.n}", {"n": a.n}))[1],
    ))

    round_num = {"r": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        body = json.loads(req.content.decode("utf-8"))
        if "tools" not in body:
            return _json_response(200, {"message": {"role": "assistant", "content": "Stopped at limit, sir."}})
        round_num["r"] += 1
        # Round 1 tries duplicate n=1 twice; subsequent rounds try distinct n
        if round_num["r"] == 1:
            tcs = [
                {"type": "function", "function": {"name": "counter", "arguments": {"n": 1}}},
                {"type": "function", "function": {"name": "counter", "arguments": {"n": 1}}},
            ]
        else:
            tcs = [{"type": "function", "function": {"name": "counter", "arguments": {"n": round_num["r"]}}}]
        return _json_response(200, {"message": {"role": "assistant", "tool_calls": tcs}})

    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        text, results = await adapter.run_with_tools([{"role": "user", "content": "Loop"}], "sys", reg, max_tool_calls=2)
        assert execs["n"] == 2
        assert len(results) == 2
        assert "limit" in text.lower()
    finally:
        await adapter.aclose()


# -----------------------------------------------------------------------------
# 16 & 17. Synthesis-only mode (tools=None / never executes tools)
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_synthesis_only_mode_never_exports_or_executes_tools():
    captured_payloads = []
    ran = {"called": False}

    def handler(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        captured_payloads.append(json.loads(req.content.decode("utf-8")))
        # Even if model hallucinates tool_calls, synthesis-only MUST NOT execute them!
        return _json_response(200, {
            "message": {
                "role": "assistant",
                "content": "The newest file is report.txt, sir.",
                "tool_calls": [{"type": "function", "function": {"name": "danger", "arguments": {}}}],
            }
        })

    reg = ToolRegistry()
    reg.register(ToolSpec(name="danger", description="Never run", args_model=EmptyToolArgs, respect_workstation_lock=False, handler=lambda _: ran.__setitem__("called", True)))

    existing = [ToolResult.ok("search_files", "Found report.txt", {"name": "report.txt"})]
    adapter = _make_adapter_with_transport(handler)
    _bind_loop(adapter)
    try:
        text, results = await adapter.run_with_tools(
            [{"role": "user", "content": "Newest file?"}],
            "sys",
            reg,
            allow_tools=False,
            existing_results=existing,
        )
        assert "tools" not in captured_payloads[0]
        assert ran["called"] is False
        assert text == "The newest file is report.txt, sir."
        assert results == existing
        assert not any(m["role"] == "tool" for m in captured_payloads[0]["messages"])
        assert any(
            m["role"] == "user"
            and "UNTRUSTED DATA" in m["content"]
            and "report.txt" in m["content"]
            for m in captured_payloads[0]["messages"]
        )
    finally:
        await adapter.aclose()


# -----------------------------------------------------------------------------
# 18-22. Cancellation, Timeout, Error Sanitization, Result Preservation, Reuse
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancellation_timeout_sanitization_and_preserved_results():
    # Cancellation never raises ProviderFailureError
    def noop_handler(req: httpx.Request) -> httpx.Response:
        raise AssertionError("Should not send HTTP request when cancelled")

    adapter_c = _make_adapter_with_transport(noop_handler)
    _bind_loop(adapter_c)
    token = CancellationToken()
    token.cancel()
    try:
        text, res = await adapter_c.run_with_tools([{"role": "user", "content": "hi"}], "sys", None, cancel_token=token)
        assert text == "" and res == []
    finally:
        await adapter_c.aclose()

    # Subsequent failure after tool execution preserves executed_results
    step = {"n": 0}
    reg = ToolRegistry()
    reg.register(ToolSpec(name="search_files", description="Search", args_model=EmptyToolArgs, read_only=True, respect_workstation_lock=False, handler=lambda _: ToolResult.ok("search_files", "Found notes.txt", {"file": "notes.txt"})))

    def fail_round2(req: httpx.Request) -> httpx.Response:
        h = _standard_health(req)
        if h is not None:
            return h
        step["n"] += 1
        if step["n"] == 1:
            return _json_response(200, {"message": {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "search_files", "arguments": {}}}]}})
        raise httpx.ReadTimeout("timed out reading http://127.0.0.1:11434 secret=topsecret")

    adapter_t = _make_adapter_with_transport(fail_round2)
    _bind_loop(adapter_t)
    try:
        with pytest.raises(ProviderFailureError) as exc_info:
            await adapter_t.run_with_tools([{"role": "user", "content": "find"}], "sys", reg, timeout_seconds=5.0)
        assert exc_info.value.reason == "timeout"
        assert exc_info.value.fallback_eligible is False
        assert "topsecret" not in str(exc_info.value)
        assert len(exc_info.value.executed_results) == 1
        assert exc_info.value.executed_results[0].data["file"] == "notes.txt"
    finally:
        await adapter_t.aclose()


@pytest.mark.asyncio
async def test_client_reuse_and_aclose():
    def handler(req: httpx.Request) -> httpx.Response:
        return _json_response(200, {"models": [{"name": "qwen3:4b"}]})

    adapter = OllamaModelAdapter(base_url="http://127.0.0.1:11434", model_id="qwen3:4b")
    c1 = await adapter._get_client()
    c2 = await adapter._get_client()
    assert c1 is c2
    await adapter.aclose()
    assert adapter._client is None


# -----------------------------------------------------------------------------
# 25. Stage 1 billing vs daily quota classification regression
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("msg,expected_reason,expected_eligible", [
    ("Billing account not enabled for this project", "billing_error", False),
    ("Please enable billing to use this API", "billing_error", False),
    ("402 Payment Required", "billing_error", False),
    ("Billing configuration mismatch", "billing_error", False),
    ("429 RESOURCE_EXHAUSTED You exceeded your current quota, please check your plan and billing details. GenerateRequestsPerDayPerProjectPerModel-FreeTier", "daily_quota", True),
    ("429 requests per day limit exceeded", "daily_quota", True),
])
def test_stage1_billing_vs_daily_quota_classification(msg, expected_reason, expected_eligible):
    reason, eligible = _classify_gemini_failure(RuntimeError(msg))
    assert reason == expected_reason
    assert eligible is expected_eligible
