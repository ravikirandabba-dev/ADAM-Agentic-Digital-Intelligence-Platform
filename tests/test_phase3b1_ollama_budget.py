"""
Phase 3B.1 Tests: Ollama Context Budget Optimization.
Validates compact schema serialization, deterministic intent-aware tool selection,
follow-up context, multi-intent handling, backward compatibility, worst-case
6-tool budget (< 1,500 est. tokens), and preservation of Gemini & security checks.
"""

import copy
import json
from unittest.mock import patch

import pytest

from adam.integrations import build_default_registry
from adam.integrations.results import ToolStatus
from adam.ollama_adapter import (
    MAX_OLLAMA_TOOLS,
    _compact_ollama_tool,
    build_compact_ollama_system_prompt,
    select_ollama_tools,
)


def _selected_names(messages, max_tools=MAX_OLLAMA_TOOLS):
    reg = build_default_registry()
    tools = reg.get_ollama_tools()
    return [t["function"]["name"] for t in select_ollama_tools(tools, messages, max_tools=max_tools)]


# -----------------------------------------------------------------------------
# 1. Compaction preserves constraints & never mutates source schemas
# -----------------------------------------------------------------------------

def test_compact_ollama_tool_preserves_constraints_and_does_not_mutate():
    reg = build_default_registry()
    search_tool = next(t for t in reg.get_ollama_tools() if t["function"]["name"] == "search_files")
    snapshot = copy.deepcopy(search_tool)

    compacted = _compact_ollama_tool(search_tool)
    # Original schema untouched
    assert search_tool == snapshot
    assert compacted is not search_tool

    # Top-level identity & description preserved
    assert compacted["function"]["name"] == "search_files"
    assert compacted["function"]["description"] == search_tool["function"]["description"]

    # Parameter-level descriptions removed, constraints preserved verbatim
    orig_params = search_tool["function"]["parameters"]
    comp_params = compacted["function"]["parameters"]
    assert "description" not in comp_params
    assert comp_params.get("additionalProperties") == orig_params.get("additionalProperties")
    assert comp_params.get("required") == orig_params.get("required")
    for prop_name, orig_prop in orig_params["properties"].items():
        comp_prop = comp_params["properties"][prop_name]
        assert "description" not in comp_prop
        for key in ("type", "enum", "minimum", "maximum", "minLength", "maxLength", "default", "anyOf"):
            if key in orig_prop:
                assert comp_prop[key] == orig_prop[key]

    assert len(json.dumps(compacted)) < len(json.dumps(search_tool))


# -----------------------------------------------------------------------------
# 2. All 16 tools reachable via deterministic intent selection
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "prompt,expected_tool",
    [
        ("Check my CPU and RAM usage", "get_system_status"),
        ("How much battery and free space is left on my drive?", "get_battery_and_disk_status"),
        ("Find my most recent txt file", "search_files"),
        ("Open file report.pdf", "find_and_open_file"),
        ("Open my Downloads folder", "open_folder"),
        ("List all open windows", "list_windows"),
        ("Minimize Notepad", "window_control"),
        ("Read what I copied to my clipboard", "read_clipboard"),
        ("Copy hello world to the clipboard", "write_clipboard"),
        ("Set volume to 40 percent", "set_volume"),
        ("Mute audio", "mute_audio"),
        ("Pause the music", "media_control"),
        ("Open Notepad", "launch_app"),
        ("Open https://example.com", "open_url"),
        ("Lock my laptop screen", "lock_workstation"),
        ("Plan my daily schedule from my notes", "skill_daily_planner"),
    ],
)
def test_every_registered_tool_selected_by_intent(prompt, expected_tool):
    names = _selected_names([{"role": "user", "content": prompt}])
    assert expected_tool in names
    assert 1 <= len(names) <= MAX_OLLAMA_TOOLS


# -----------------------------------------------------------------------------
# 3. Follow-ups, multi-intent, ambiguous fallback, and backward compat
# -----------------------------------------------------------------------------

def test_followup_context_and_multi_intent_and_fallback():
    # Pronoun follow-up uses recent user turn
    follow = _selected_names([
        {"role": "user", "content": "Open Notepad"},
        {"role": "assistant", "content": "I've opened Notepad, sir."},
        {"role": "user", "content": "Close it"},
    ])
    assert "window_control" in follow
    assert "launch_app" in follow

    # Multi-intent keeps directly requested tools within max_tools=6
    multi = _selected_names([
        {"role": "user", "content": "Check my CPU, battery, and mute the audio"},
    ])
    assert "get_system_status" in multi
    assert "get_battery_and_disk_status" in multi
    assert "mute_audio" in multi
    assert len(multi) <= MAX_OLLAMA_TOOLS

    # Ambiguous / general request returns compact safe core
    ambig = _selected_names([{"role": "user", "content": "What is 25 times 4?"}])
    assert set(ambig) == {"get_system_status", "get_battery_and_disk_status", "launch_app", "open_folder"}

    # More than 6 intents matched caps strictly at 6 without crashing
    many = _selected_names([
        {"role": "user", "content": "Check CPU, battery, find files, open downloads, list windows, read clipboard, mute audio, pause music, lock screen, open github.com, plan my day"},
    ])
    assert len(many) == MAX_OLLAMA_TOOLS


def test_small_registry_preserves_all_tools_and_never_selects_unavailable():
    small_tools = [
        {"type": "function", "function": {"name": f"custom_{i}", "description": "d", "parameters": {"type": "object", "properties": {}}}}
        for i in range(4)
    ]
    selected = select_ollama_tools(small_tools, [{"role": "user", "content": "anything"}], max_tools=6)
    assert [t["function"]["name"] for t in selected] == [f"custom_{i}" for i in range(4)]

    # Absent tool name is never injected
    selected_subset = select_ollama_tools(small_tools + [
        {"type": "function", "function": {"name": f"extra_{i}", "description": "d", "parameters": {"type": "object", "properties": {}}}}
        for i in range(5)
    ], [{"role": "user", "content": "lock screen"}], max_tools=6)
    assert "lock_workstation" not in [t["function"]["name"] for t in selected_subset]


# -----------------------------------------------------------------------------
# 4. Worst-case 6-tool budget strictly < 1,500 est. tokens
# -----------------------------------------------------------------------------

def test_worst_case_six_compacted_tools_under_1500_token_budget():
    reg = build_default_registry()
    prompt = build_compact_ollama_system_prompt(synthesis_only=False)
    compacted_all = [_compact_ollama_tool(t) for t in reg.get_ollama_tools()]
    top_6_largest = sorted(compacted_all, key=lambda t: len(json.dumps(t)), reverse=True)[:MAX_OLLAMA_TOOLS]
    est_tokens = (len(prompt) + len(json.dumps(top_6_largest))) / 4.0
    assert est_tokens < 1500, f"Worst-case 6 compacted tools exceeded budget: {est_tokens:.1f}"


# -----------------------------------------------------------------------------
# 5. Gemini export unchanged & unexported tool cannot bypass ToolRegistry
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_export_unchanged_and_registry_blocks_unexported_or_unauthorized():
    reg = build_default_registry()
    gemini_tools = reg.get_gemini_tools()
    decls = gemini_tools[0].function_declarations
    assert len(decls) == 16

    # Hallucinated / unknown tool fails closed in ToolRegistry
    unknown = await reg.execute("evil_unregistered_tool", {})
    assert unknown.status == ToolStatus.ERROR

    # Even if called directly, lock_workstation remains confirmation/permission gated
    with patch("adam.integrations.permissions.is_workstation_locked", return_value=False):
        lock_res = await reg.execute("lock_workstation", {})
    assert lock_res.status in (ToolStatus.CONFIRMATION_REQUIRED, ToolStatus.DENIED)
