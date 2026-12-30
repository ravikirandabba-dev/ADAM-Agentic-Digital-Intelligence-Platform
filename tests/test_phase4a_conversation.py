"""
Phase 4A Tests: Natural Conversation & Context Intelligence.
Tests ConversationManager and AdamDaemon integration with mocked ModelRouter,
desktop dispatcher, and voice manager (no live API calls, no app launches).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adam.conversation import ConversationManager, IntentType
from adam.tools import APP_MAP
import adam_daemon


def _make_fake_daemon():
    """Creates an isolated AdamDaemon instance with mocked router/voice/pipeline."""
    with patch("adam_daemon.build_default_registry") as mock_reg, \
         patch("adam_daemon.AdamDaemon._init_model_router") as mock_init_router:
        fake_reg = MagicMock()
        mock_reg.return_value = fake_reg
        fake_router = MagicMock()
        fake_router.model_name = "gemini-3-flash-preview"
        fake_router.get_status.return_value = {
            "primary_provider": "gemini",
            "last_provider_used": "gemini",
        }
        fake_router.run_with_tools = AsyncMock(return_value=("That's fifty, sir.", []))
        mock_init_router.return_value = fake_router
        daemon = adam_daemon.AdamDaemon()
    daemon.running = True
    daemon.pipeline = None
    return daemon


# -----------------------------------------------------------------------------
# 1. ConversationManager unit tests: history, staleness, bounds
# -----------------------------------------------------------------------------

def test_multi_turn_context_and_stale_pruning():
    clock = {"t": 100.0}
    cm = ConversationManager(stale_after_seconds=60.0, time_fn=lambda: clock["t"])

    cm.record_turn("user", "What is 25 times 4?")
    cm.record_turn("assistant", "That's 100, sir.")
    cm.record_entity("app", "notepad")

    clock["t"] = 120.0
    cm.record_turn("user", "What is half of that?")
    msgs = cm.get_context_messages()
    assert [m["content"] for m in msgs] == [
        "What is 25 times 4?",
        "That's 100, sir.",
        "What is half of that?",
    ]
    assert cm.get_entity("app") == "notepad"

    # Advance past stale threshold -> old unrelated turns & entity expire
    clock["t"] = 200.0
    cm.record_turn("user", "Tell me a joke")
    fresh_msgs = cm.get_context_messages()
    assert [m["content"] for m in fresh_msgs] == ["Tell me a joke"]
    assert cm.get_entity("app") is None


def test_context_character_budget_keeps_ollama_compact():
    cm = ConversationManager(max_context_messages=10, max_context_chars=120)
    for i in range(6):
        cm.record_turn("user", f"msg-{i} " + ("x" * 40))
    ctx = cm.get_context_messages()
    assert len(ctx) >= 1
    assert sum(len(m["content"]) for m in ctx) <= 120
    assert ctx[-1]["content"].startswith("msg-5")


# -----------------------------------------------------------------------------
# 2. Intent classification
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "utterance,expected_intent",
    [
        ("Adam, go to sleep", IntentType.SLEEP),
        ("Goodnight", IntentType.SLEEP),
        ("Hello Adam", IntentType.CONVERSATIONAL),
        ("Good morning, how are you?", IntentType.CONVERSATIONAL),
        ("What are parameters in Python?", IntentType.CONVERSATIONAL),
        ("What is 25 times 4?", IntentType.CONVERSATIONAL),
        ("Why?", IntentType.CONVERSATIONAL),
        ("Open Notepad", IntentType.DESKTOP_COMMAND),
        ("Adam, open Chrome", IntentType.DESKTOP_COMMAND),
        ("Set volume to 40 percent", IntentType.DESKTOP_COMMAND),
        ("Open Chrome and set volume to 40%", IntentType.MULTI_STEP),
        ("Check my battery and then open Notepad", IntentType.MULTI_STEP),
        ("Open", IntentType.AMBIGUOUS),
        ("Set volume", IntentType.AMBIGUOUS),
        ("Find", IntentType.AMBIGUOUS),
        ("Open it", IntentType.AMBIGUOUS),   # no referent yet
        ("Close that", IntentType.AMBIGUOUS),  # no referent yet
    ],
)
def test_intent_classification_distinguishes_all_categories(utterance, expected_intent):
    cm = ConversationManager()
    res = cm.classify_intent(utterance, known_apps=APP_MAP)
    assert res.intent == expected_intent


# -----------------------------------------------------------------------------
# 3. Follow-up references, confirmation safety, and replay
# -----------------------------------------------------------------------------

def test_followup_references_resolve_fresh_entities_and_gate_close():
    clock = {"t": 10.0}
    cm = ConversationManager(stale_after_seconds=60.0, time_fn=lambda: clock["t"])

    cm.record_action("open folder downloads", action_name="open_folder", target="downloads", success=True)
    res_open = cm.classify_intent("open it", known_apps=APP_MAP)
    assert res_open.intent == IntentType.FOLLOWUP_REFERENCE
    assert res_open.resolved_command == "open folder downloads"

    cm.record_action("open notepad", action_name="launch_app", target="notepad", success=True)
    res_open_app = cm.classify_intent("open that", known_apps=APP_MAP)
    assert res_open_app.intent == IntentType.FOLLOWUP_REFERENCE
    assert res_open_app.resolved_command == "open notepad"

    res_close = cm.classify_intent("close it", known_apps=APP_MAP)
    assert res_close.intent == IntentType.FOLLOWUP_REFERENCE
    assert res_close.resolved_command == "close notepad"
    assert res_close.requires_confirmation is True

    res_replay = cm.classify_intent("do the same again", known_apps=APP_MAP)
    assert res_replay.intent == IntentType.FOLLOWUP_REFERENCE
    assert res_replay.resolved_command == "open notepad"
    assert res_replay.is_explicit_replay is True

    # Non-replayable confirmation-gated action must NOT auto-replay
    cm.record_action(
        "lock workstation",
        action_name="lock_workstation",
        target="",
        success=False,
        replayable=False,
        requires_confirmation=True,
    )
    res_no_replay = cm.classify_intent("do the same again", known_apps=APP_MAP)
    assert res_no_replay.intent == IntentType.AMBIGUOUS

    # After staleness window, 'open it' must ask clarification instead of acting on stale entity
    clock["t"] = 200.0
    res_stale = cm.classify_intent("open it", known_apps=APP_MAP)
    assert res_stale.intent == IntentType.AMBIGUOUS
    assert res_stale.clarification_question is not None


# -----------------------------------------------------------------------------
# 4. Clarification retention, non-repetition, and superseding
# -----------------------------------------------------------------------------

def test_clarification_retains_task_avoids_verbatim_repeat_and_supersedes():
    cm = ConversationManager()

    first = cm.classify_intent("open", known_apps=APP_MAP)
    assert first.intent == IntentType.AMBIGUOUS
    assert first.clarification_question == "What would you like me to open, sir?"

    # Calling ambiguous 'open' again does NOT repeat the exact same sentence verbatim
    second = cm.classify_intent("open", known_apps=APP_MAP)
    assert second.intent == IntentType.AMBIGUOUS
    assert second.clarification_question != first.clarification_question

    # Answering the retained clarification resolves to 'open Notepad'
    resolved = cm.classify_intent("Notepad", known_apps=APP_MAP)
    assert resolved.intent == IntentType.DESKTOP_COMMAND
    assert resolved.resolved_command == "open Notepad"
    assert cm.get_pending_clarification() is None

    # A new conversational question supersedes any pending clarification
    cm.classify_intent("set volume", known_apps=APP_MAP)
    assert cm.get_pending_clarification() is not None
    superseded = cm.classify_intent("What is Python?", known_apps=APP_MAP)
    assert superseded.intent == IntentType.CONVERSATIONAL
    assert cm.get_pending_clarification() is None


# -----------------------------------------------------------------------------
# 5. AdamDaemon end-to-end orchestration tests
# -----------------------------------------------------------------------------

def test_daemon_records_fast_path_turn_so_followup_why_has_context():
    daemon = _make_fake_daemon()
    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command", return_value=(True, "I've opened your Downloads folder, sir, though I couldn't confirm it has focus.")):
        r1 = daemon._execute_command_text("open folder downloads", is_typed=True)
    assert "Downloads folder" in r1

    daemon.model_router.run_with_tools = AsyncMock(
        return_value=("Windows didn't confirm focus on Explorer, sir.", [])
    )
    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command", return_value=None):
        r2 = daemon._execute_command_text("why", is_typed=True)

    assert "focus" in r2.lower()
    sent_messages = daemon.model_router.run_with_tools.call_args.args[0]
    assert any("open folder downloads" in m["content"].lower() for m in sent_messages)
    assert any("couldn't confirm it has focus" in m["content"].lower() for m in sent_messages)


def test_daemon_ambiguous_request_asks_clarification_without_tool_or_llm():
    daemon = _make_fake_daemon()
    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command") as mock_dispatch:
        reply = daemon._execute_command_text("open", is_typed=True)

    assert "what would you like me to open, sir?" in reply.lower()
    mock_dispatch.assert_not_called()
    daemon.model_router.run_with_tools.assert_not_called()


def test_daemon_duplicate_prevention_and_explicit_replay():
    daemon = _make_fake_daemon()
    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command", return_value=(True, "I've opened Notepad, sir.")) as mock_dispatch:
        r1 = daemon._execute_command_text("open Notepad", is_typed=True)
        r2 = daemon._execute_command_text("open Notepad", is_typed=True)  # immediate duplicate
        r3 = daemon._execute_command_text("do the same again", is_typed=True)  # explicit replay

    assert r1 == "I've opened Notepad, sir."
    assert "just ran that" in r2.lower()
    assert r3 == "I've opened Notepad, sir."
    assert mock_dispatch.call_count == 2


def test_daemon_close_it_followup_requires_confirmation_never_executes():
    daemon = _make_fake_daemon()
    daemon.conversation.record_action("open notepad", action_name="launch_app", target="notepad", success=True)
    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command") as mock_dispatch:
        reply = daemon._execute_command_text("close it", is_typed=True)

    assert "confirmation" in reply.lower()
    assert "close notepad" in reply.lower()
    mock_dispatch.assert_not_called()
    daemon.model_router.run_with_tools.assert_not_called()


def test_daemon_multi_step_bypasses_fast_path_and_uses_model_router():
    daemon = _make_fake_daemon()
    fake_tr = SimpleNamespace(
        tool_name="launch_app",
        status=SimpleNamespace(value="success"),
        data={"app_name": "chrome"},
        spoken_summary="I've opened Google Chrome, sir.",
    )
    daemon.model_router.run_with_tools = AsyncMock(
        return_value=("I've opened Chrome and set the volume to 40 percent, sir.", [fake_tr])
    )
    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command") as mock_dispatch:
        reply = daemon._execute_command_text("Open Chrome and set volume to 40%", is_typed=True)

    mock_dispatch.assert_not_called()
    daemon.model_router.run_with_tools.assert_called_once()
    assert "chrome" in reply.lower()
    assert daemon.conversation.get_entity("app") == "chrome"


def test_daemon_honest_tool_failure_and_backward_compat_external_history():
    daemon = _make_fake_daemon()
    # Pre-populate external history directly (backward compatibility)
    daemon.conversation_history.append({"role": "user", "content": "My favorite color is blue"})
    daemon.conversation_history.append({"role": "assistant", "content": "Noted, sir."})

    with patch("adam_daemon.UnifiedVoiceManager.speak"), \
         patch("adam_daemon.dispatch_desktop_command", return_value=(False, "I tried launching VS Code, sir, but its main window didn't appear within 12 seconds.")):
        fail_reply = daemon._execute_command_text("open vscode", is_typed=True)

    assert "didn't appear" in fail_reply.lower()
    assert any(m["content"] == "My favorite color is blue" for m in daemon.conversation_history)
    assert any("didn't appear" in m["content"].lower() for m in daemon.conversation_history)
