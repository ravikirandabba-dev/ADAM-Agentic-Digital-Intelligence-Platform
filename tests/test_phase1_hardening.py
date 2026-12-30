"""
Phase 1 Hardening Regression Tests.
Covers:
1. Duplicate registration rejected unless allow_override=True.
2. Invalid tool names rejected by ToolSpec.
3. Schema validation error messages include offending field name (loc).
4. Unknown skill.json parameter types rejected instead of defaulting to Any.
5. local_desktop explicitly disabled in permissions.json marks tools unavailable.
6. read_only / risk_level metadata present and does not bypass permission checks.
7. Multi-step chained tool calls (round 1 -> round 2 -> final reply).
8. Parallel same-tool calls return correctly paired FunctionResponse IDs.
9. Duplicate identical tool call short-circuiting within one turn.
10. Mid-loop cancellation skips subsequent tool calls AND final synthesis call.
11. Malformed non-dict fc.args returns error FunctionResponse without crashing.
12. Transient retry on 503/429 vs immediate fail on 401/403 + client reuse.
13. Legacy daemon JSON fallback routes through ToolRegistry (never bypassing it).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from adam.integrations import (
    EmptyToolArgs,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    ToolStatus,
    build_default_registry,
)
from adam.integrations.registry import _json_type_to_python, _register_skills
from adam.models import GeminiModelAdapter
from adam.skills_engine import Skill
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
# Registry & Schema Hardening
# -----------------------------------------------------------------------------

def test_duplicate_tool_registration_rejected():
    reg = ToolRegistry()
    spec1 = ToolSpec(name="ping_tool", description="First", args_model=EmptyToolArgs, handler=lambda _: ToolResult.ok("ping_tool", "ok"))
    spec2 = ToolSpec(name="ping_tool", description="Second", args_model=EmptyToolArgs, handler=lambda _: ToolResult.ok("ping_tool", "ok2"))
    reg.register(spec1)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(spec2)

    # Explicit override allowed
    reg.register(spec2, allow_override=True)
    assert reg.get("ping_tool").description == "Second"


@pytest.mark.parametrize("bad_name", ["bad name", "tool/path", "1starts_with_digit", "", "a" * 65])
def test_invalid_tool_name_rejected(bad_name):
    with pytest.raises(ValidationError):
        ToolSpec(name=bad_name, description="desc", args_model=EmptyToolArgs, handler=lambda _: None)


@pytest.mark.asyncio
async def test_validation_error_includes_offending_field_name():
    reg = build_default_registry()
    res = await reg.execute("set_volume", {"percent": 250})
    assert res.success is False
    assert "percent" in (res.error or "")
    assert "percent" in res.spoken_summary

    res_path = await reg.execute("find_and_open_file", {"query": "../secret.txt"})
    assert res_path.success is False
    assert "query" in (res_path.error or "")


def test_unknown_skill_parameter_type_rejected():
    with pytest.raises(ValueError, match="Unsupported skill parameter type"):
        _json_type_to_python("arbitrary_python_object")

    reg = ToolRegistry()
    bad_skill = Skill(
        skill_dir=SimpleNamespace(name="bad_skill"),
        manifest={
            "id": "bad_skill",
            "name": "Bad Skill",
            "description": "Invalid param type",
            "parameters": {"type": "object", "properties": {"x": {"type": "eval_code"}}, "required": ["x"]},
        },
    )
    with patch("adam.integrations.registry.SkillsRegistry.discover_skills", return_value={"bad_skill": bad_skill}):
        _register_skills(reg)
    assert reg.get("skill_bad_skill") is None


def test_local_desktop_disabled_marks_tools_unavailable():
    reg = build_default_registry()
    fake_connectors = {
        "local_desktop": {"name": "Local Desktop Control", "status": "disabled", "verified": False}
    }
    with patch("adam.integrations.registry.PermissionsManager.get_connectors", return_value=fake_connectors):
        search_spec = reg.get("search_files")
        avail, reason = reg.check_availability(search_spec)
        assert avail is False
        assert "disabled" in reason
        callable_names = {t.name for t in reg.list_tools(only_available=True)}
        assert "search_files" not in callable_names
        assert "launch_app" not in callable_names


def test_read_only_metadata_and_permission_enforcement():
    reg = build_default_registry()
    assert reg.get("search_files").read_only is True
    assert reg.get("get_system_status").read_only is True
    assert reg.get("find_and_open_file").read_only is False
    assert reg.get("launch_app").read_only is False

    # read_only=True must NEVER bypass PermissionsManager enforcement
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False), \
         patch("adam.permissions.PermissionsManager.check_grant", return_value=(False, "denied", "Blocked, sir.")):
        res = asyncio.run(reg.execute("search_files", {"folder": "downloads"}))
        assert res.success is False
        assert res.status == ToolStatus.DENIED


# -----------------------------------------------------------------------------
# Gemini Function-Calling Loop Hardening
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_client_reuse_across_calls(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    fake_client = MagicMock()
    with patch("google.genai.Client", return_value=fake_client) as mock_cls:
        c1 = adapter._get_client()
        c2 = adapter._get_client()
    assert c1 is c2
    mock_cls.assert_called_once()


@pytest.mark.asyncio
async def test_multi_step_chained_tool_calls(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = ToolRegistry()

    reg.register(ToolSpec(name="step_one", description="Step 1", args_model=EmptyToolArgs, read_only=True, respect_workstation_lock=False, handler=lambda _: ToolResult.ok("step_one", "Got step 1", {"next": "step_two"})))
    reg.register(ToolSpec(name="step_two", description="Step 2", args_model=EmptyToolArgs, read_only=True, respect_workstation_lock=False, handler=lambda _: ToolResult.ok("step_two", "Got step 2", {"answer": "done"})))

    responses = [
        _fake_resp(function_calls=[SimpleNamespace(id="c1", name="step_one", args={})]),
        _fake_resp(function_calls=[SimpleNamespace(id="c2", name="step_two", args={})]),
        _fake_resp(text="Both steps succeeded, sir."),
    ]
    with patch.object(adapter, "_call_genai_sync", side_effect=lambda *_: responses.pop(0)):
        text, results = await adapter.run_with_tools([{"role": "user", "content": "Run both"}], "sys", reg, max_tool_calls=3)

    assert [r.tool_name for r in results] == ["step_one", "step_two"]
    assert text == "Both steps succeeded, sir."


@pytest.mark.asyncio
async def test_parallel_same_tool_calls_pair_response_ids(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = ToolRegistry()
    seen_folders = []

    from pydantic import BaseModel
    class _FolderArgs(BaseModel):
        folder: str

    def _search(args: _FolderArgs):
        seen_folders.append(args.folder)
        return ToolResult.ok("search_files", f"Checked {args.folder}", {"folder": args.folder})

    reg.register(ToolSpec(name="search_files", description="Search", args_model=_FolderArgs, read_only=True, respect_workstation_lock=False, handler=_search))

    fc_a = SimpleNamespace(id="id_dl", name="search_files", args={"folder": "downloads"})
    fc_b = SimpleNamespace(id="id_doc", name="search_files", args={"folder": "documents"})
    responses = [
        _fake_resp(function_calls=[fc_a, fc_b]),
        _fake_resp(text="Checked both folders, sir."),
    ]
    captured_contents = []

    def _fake_call(contents, config):
        captured_contents.append(list(contents))
        return responses.pop(0)

    with patch.object(adapter, "_call_genai_sync", side_effect=_fake_call):
        text, results = await adapter.run_with_tools([{"role": "user", "content": "Check both"}], "sys", reg)

    assert seen_folders == ["downloads", "documents"]
    assert len(results) == 2
    fr_parts = captured_contents[1][-1].parts
    assert [p.function_response.id for p in fr_parts] == ["id_dl", "id_doc"]
    assert [p.function_response.response["data"]["folder"] for p in fr_parts] == ["downloads", "documents"]
    assert text == "Checked both folders, sir."


@pytest.mark.asyncio
async def test_duplicate_identical_tool_call_short_circuited(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = ToolRegistry()
    calls = {"n": 0}

    def _handler(_):
        calls["n"] += 1
        return ToolResult.ok("status_check", "All good", {"n": calls["n"]})

    reg.register(ToolSpec(name="status_check", description="Status", args_model=EmptyToolArgs, read_only=True, respect_workstation_lock=False, handler=_handler))

    responses = [
        _fake_resp(function_calls=[
            SimpleNamespace(id="d1", name="status_check", args={}),
            SimpleNamespace(id="d2", name="status_check", args={}),
        ]),
        _fake_resp(text="All good, sir."),
    ]
    captured = []

    def _fake_call(contents, config):
        captured.append(list(contents))
        return responses.pop(0)

    with patch.object(adapter, "_call_genai_sync", side_effect=_fake_call):
        _, results = await adapter.run_with_tools([{"role": "user", "content": "Check"}], "sys", reg)

    assert calls["n"] == 1
    assert len(results) == 1
    second_resp = captured[1][-1].parts[1].function_response.response
    assert second_resp.get("duplicate_call_skipped") is True


@pytest.mark.asyncio
async def test_mid_loop_cancellation_skips_final_synthesis(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = ToolRegistry()
    token = CancellationToken()

    def _cancelling_handler(_):
        token.cancel()
        return ToolResult.ok("step_one", "Done before cancel")

    reg.register(ToolSpec(name="step_one", description="Step", args_model=EmptyToolArgs, respect_workstation_lock=False, handler=_cancelling_handler))

    call_count = {"n": 0}

    def _fake_call(contents, config):
        call_count["n"] += 1
        return _fake_resp(function_calls=[SimpleNamespace(id="c1", name="step_one", args={})])

    with patch.object(adapter, "_call_genai_sync", side_effect=_fake_call):
        text, results = await adapter.run_with_tools(
            [{"role": "user", "content": "Go"}],
            "sys",
            reg,
            cancel_token=token,
            max_tool_calls=1,
        )

    assert call_count["n"] == 1  # No extra synthesis call after cancel!
    assert text == ""
    assert len(results) == 1


@pytest.mark.asyncio
async def test_malformed_fc_args_returns_error_payload_without_crashing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = build_default_registry()

    bad_fc = SimpleNamespace(id="bad1", name="set_volume", args=["not", "a", "dict"])
    responses = [
        _fake_resp(function_calls=[bad_fc]),
        _fake_resp(text="Sorry, sir, I couldn't parse those arguments."),
    ]
    captured = []

    def _fake_call(contents, config):
        captured.append(list(contents))
        return responses.pop(0)

    with patch.object(adapter, "_call_genai_sync", side_effect=_fake_call):
        text, results = await adapter.run_with_tools([{"role": "user", "content": "Volume"}], "sys", reg)

    assert results == []
    assert "couldn't parse" in text.lower()
    err_resp = captured[1][-1].parts[0].function_response.response
    assert err_resp["status"] == "error"
    assert err_resp["success"] is False


@pytest.mark.asyncio
async def test_transient_retry_once_and_no_retry_on_401(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890abcdefgh")
    adapter = GeminiModelAdapter()
    reg = build_default_registry()

    # 1. Transient 503 retries once and succeeds
    attempts = {"n": 0}

    def _flaky_503(*_):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("503 Service Unavailable")
        return _fake_resp(text="Recovered, sir.")

    with patch.object(adapter, "_call_genai_sync", side_effect=_flaky_503):
        text, _ = await adapter.run_with_tools([{"role": "user", "content": "Hi"}], "sys", reg, timeout_seconds=10.0)
    assert attempts["n"] == 2
    assert text == "Recovered, sir."

    # 2. Non-retryable 401 fails immediately without retrying
    auth_attempts = {"n": 0}

    def _fail_401(*_):
        auth_attempts["n"] += 1
        raise RuntimeError("401 Unauthorized invalid api key")

    with patch.object(adapter, "_call_genai_sync", side_effect=_fail_401):
        with pytest.raises(RuntimeError, match="Authentication failed"):
            await adapter.run_with_tools([{"role": "user", "content": "Hi"}], "sys", reg, timeout_seconds=10.0)
    assert auth_attempts["n"] == 1

    # 3. Daily quota exhaustion (429 per day) does NOT waste a retry request
    quota_attempts = {"n": 0}

    def _fail_daily_quota(*_):
        quota_attempts["n"] += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED You exceeded your current quota GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with patch.object(adapter, "_call_genai_sync", side_effect=_fail_daily_quota):
        with pytest.raises(RuntimeError, match="rate limit or quota"):
            await adapter.run_with_tools([{"role": "user", "content": "Hi"}], "sys", reg, timeout_seconds=10.0)
    assert quota_attempts["n"] == 1


# -----------------------------------------------------------------------------
# Legacy Daemon Fallback Unification
# -----------------------------------------------------------------------------

def test_daemon_legacy_json_fallback_routes_through_tool_registry():
    from adam_daemon import AdamDaemon

    daemon = AdamDaemon()
    daemon.pipeline = MagicMock()

    async def _fake_legacy_json(*args, **kwargs):
        return '{"action": "volume", "parameters": {"percent": 40}}', []

    fake_adapter = MagicMock()
    fake_adapter.provider_name = "LegacyProvider"
    fake_adapter.model_name = "legacy-1"
    fake_adapter.run_with_tools = _fake_legacy_json

    expected_res = ToolResult.ok("set_volume", "Volume's at 40 percent, sir.")

    with patch("adam_daemon.dispatch_desktop_command", return_value=None), \
         patch.object(daemon.model_router, "run_with_tools", side_effect=_fake_legacy_json), \
         patch.object(daemon.tool_registry, "execute", return_value=expected_res) as mock_exec, \
         patch("adam_daemon.UnifiedVoiceManager.speak"):
        reply = daemon._execute_command_text("Make it moderately quiet", is_typed=True)

    assert reply == "Volume's at 40 percent, sir."
    mock_exec.assert_called_once()
    assert mock_exec.call_args.args[0] == "set_volume"
    assert mock_exec.call_args.args[1] == {"percent": 40}
