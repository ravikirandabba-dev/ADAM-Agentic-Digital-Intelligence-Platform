"""
ADAM Hands-Free Windows Background Daemon.
Runs continuously in the background with NO browser, NO localhost web server,
and NO console window (when launched with pythonw.exe).

Features:
- Single-instance mutex preventing duplicate processes.
- Spoken-name wake detection ("Adam" / "Hey Adam") using local offline Vosk model.
- Natural neural voice output via Edge-TTS (Guy Neural default), with ElevenLabs & Windows SAPI fallbacks.
- Multi-turn conversation ("What is 25 times 4?" -> "What is half of that?") without repeating the wake word.
- Spoken interruption: "Adam, stop" halts speech output promptly while ignoring voice echo.
- Unified tool registry with Pydantic validation, central permission checks, and native Gemini function calling.
- Warm, conversational chief-of-staff tone addressing the user as 'sir' with contractions.
- Preserves natural questions like "What are parameters in Python?" without keyword censoring.
- Windows workstation lock detection (pauses commands when locked).
- Authenticated, framed local IPC socket (127.0.0.1:48123) for status, muting, redacted diagnostics, and quit.
"""

import sys
import os
import re
import time
import json
import asyncio
import inspect
import socket
import threading
from pathlib import Path
from typing import Optional, List, Dict

import win32event
import win32api
import winerror

from adam.config import Settings
from adam.conversation import ConversationManager, IntentType
from adam.developer import DeveloperAssistant
from adam.memory import MemoryManager
from adam.planner import TaskPlanner
from adam.productivity import ProductivityManager
from adam.identity import IdentityManager
from adam.models import GeminiModelAdapter
from adam.model_router import ModelRouter
from adam.voice import UnifiedVoiceManager, CancellationToken
from adam.tools import (
    APP_MAP,
    dispatch_desktop_command,
    normalize_command_text,
    is_workstation_locked,
    DesktopTools,
    extract_structured_action,
    clean_text_for_speech
)
from adam.permissions import PermissionsManager
from adam.integrations import build_default_registry
from adam.audio import UnifiedAudioPipeline, AudioMode
from adam.diagnostics import DiagnosticTracker
from adam.security import (
    get_or_create_ipc_token,
    verify_ipc_token,
    send_framed_json,
    recv_framed_json,
    sanitize_error_message,
)

IPC_HOST = "127.0.0.1"
IPC_PORT = 48123
MUTEX_NAME = "Global\\ADAM_Background_Assistant_SingleInstance_Mutex"


class AdamDaemon:
    def __init__(self):
        self.running = False
        self.mutex = None
        self.ipc_thread = None
        self.ipc_server = None

        self.pipeline: Optional[UnifiedAudioPipeline] = None
        self.conversation = ConversationManager()
        self.conversation_history: List[Dict[str, str]] = []
        self.history_lock = threading.Lock()
        self.active_cancel_token: Optional[CancellationToken] = None

        # Auto-sleep timer after speaking
        self.followup_timer: Optional[threading.Timer] = None
        self.diagnostics = DiagnosticTracker.get_instance()
        self._ipc_token = get_or_create_ipc_token()
        self.tool_registry = build_default_registry()
        self.planner = TaskPlanner()
        self.memory = MemoryManager()
        self.productivity = ProductivityManager(notify_fn=self._on_reminder_due)
        self.developer = DeveloperAssistant()
        self.model_router = self._init_model_router()
        self._model_router_closed = False

    def _init_model_router(self) -> ModelRouter:
        """Initializes exactly one long-lived ModelRouter safely without crashing if Ollama config is invalid."""
        try:
            return ModelRouter()
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Fallback model configuration unavailable.")
            self.diagnostics.record_event("MODEL_ROUTER_INIT", f"Ollama fallback disabled at startup: {safe_err}")
            return ModelRouter(primary=GeminiModelAdapter(), fallback=None, fallback_enabled=False)

    def _close_model_router(self) -> None:
        """Cleanly closes the daemon-owned ModelRouter once during shutdown."""
        if getattr(self, "_model_router_closed", False) or not getattr(self, "model_router", None):
            return
        self._model_router_closed = True
        loop = None
        try:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(self.model_router.aclose())
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Model router cleanup error.")
            self.diagnostics.record_event("MODEL_ROUTER_CLOSE", safe_err)
        finally:
            if loop is not None:
                try:
                    loop.close()
                except Exception:
                    pass

    def acquire_single_instance_mutex(self) -> bool:
        """Ensures only one instance of ADAM daemon runs at a time."""
        try:
            self.mutex = win32event.CreateMutex(None, False, MUTEX_NAME)
            if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
                print("[Daemon] Another instance of ADAM is already running. Exiting.")
                return False
            return True
        except Exception as e:
            print(f"[Daemon] Mutex check error ({e}), relying on IPC port check.")
            return True

    def start(self):
        if not self.acquire_single_instance_mutex():
            sys.exit(0)

        self.running = True
        wake_desc = "Spoken name 'Adam' (Local offline Vosk model)" if Settings.WAKE_TRIGGER != "claps" else f"Two claps ({int(Settings.CLAP_MIN_INTERVAL * 1000)}ms - {int(Settings.CLAP_MAX_INTERVAL * 1000)}ms)"
        print("=" * 60)
        print("      ADAM Hands-Free Windows Background Daemon")
        print("=" * 60)
        print(f"Timezone:     {Settings.USER_TIMEZONE}")
        print(f"Active Voice: {UnifiedVoiceManager.get_active_voice_description()}")
        print(f"Wake Trigger: {wake_desc}")
        print(f"Address Mode: 'sir'")
        router_st = self.model_router.get_status()
        fb_state = "Enabled" if router_st.get("fallback_enabled") else "Disabled"
        print(f"AI Router:    Primary={router_st.get('primary_provider')} | Fallback={fb_state} (Ollama configured: {router_st.get('ollama_configured')})")
        print("=" * 60)

        # 1. Start IPC Control Server
        self._start_ipc_server()

        # 2. Start Unified Microphone Pipeline
        self.pipeline = UnifiedAudioPipeline(
            on_wake_only=self._on_wake_only,
            on_wake_command=self._on_wake_command,
            on_speech_captured=self._on_speech,
            on_interrupt=self._on_interrupt,
            on_clap_detected=self._on_clap
        )
        self.pipeline.start()

        # 3. Start Bounded Reminder Scheduler (recovers missed reminders honestly)
        self.productivity.start_scheduler()
        for missed_notice in self.productivity.pop_missed_notices():
            self.diagnostics.record_event("REMINDER_MISSED", missed_notice)
            UnifiedVoiceManager.speak(missed_notice, async_mode=True)

        if Settings.WAKE_TRIGGER == "claps":
            print("[Daemon] Ready in STANDBY mode. Listening for TWO physical claps to wake.")
        else:
            print("[Daemon] Ready in STANDBY mode. Listening for spoken name 'Adam' or 'Hey Adam' to wake.")
        self.diagnostics.record_event("DAEMON_START", f"ADAM daemon initialized in STANDBY mode (Trigger: {Settings.WAKE_TRIGGER}).")

        try:
            while self.running:
                time.sleep(0.5)
        except (KeyboardInterrupt, SystemExit):
            self.shutdown()

    def shutdown(self):
        """Cleanly releases microphone hardware, stops IPC, and terminates."""
        print("\n[Daemon] Shutting down ADAM...")
        self.running = False
        self.diagnostics.record_event("DAEMON_SHUTDOWN", "Shutting down ADAM daemon.")

        if self.followup_timer:
            self.followup_timer.cancel()

        UnifiedVoiceManager.stop()

        if self.pipeline:
            self.pipeline.stop()

        if self.ipc_server:
            try:
                self.ipc_server.close()
            except Exception:
                pass

        self._close_model_router()

        if getattr(self, "productivity", None) is not None:
            try:
                self.productivity.stop()
            except Exception:
                pass

        if getattr(self, "memory", None) is not None:
            try:
                self.memory.close()
            except Exception:
                pass

        if self.mutex:
            try:
                win32api.CloseHandle(self.mutex)
            except Exception:
                pass

        print("[Daemon] Shutdown complete. Microphone released.")
        sys.exit(0)

    # -------------------------------------------------------------------------
    # Audio Event Handlers
    # -------------------------------------------------------------------------

    def _on_reminder_due(self, message: str) -> None:
        """Speaks a due reminder notification safely through ADAM's existing voice pipeline."""
        self.diagnostics.record_event("REMINDER_FIRED", message, spoken_text=message)
        try:
            self._speak_with_pipeline_protection(message)
        except Exception:
            pass

    def _on_clap(self):
        """Triggered immediately when two claps confirm wake-up."""
        print("[Event] Two-clap wake confirmed. Ready chime played. Now LISTENING...")
        if self.followup_timer:
            self.followup_timer.cancel()

    def _on_wake_only(self):
        """
        Triggered when user speaks the wake word 'Adam' alone.
        Acknowledges once with a friendly 'Yes, sir?' using the active voice,
        then transitions to LISTENING mode with self-trigger protection.
        """
        print("[Event] Spoken wake word 'Adam' confirmed. Replying 'Yes, sir?'...")
        if self.followup_timer:
            self.followup_timer.cancel()

        if self.active_cancel_token:
            self.active_cancel_token.cancel()
        self.active_cancel_token = CancellationToken()

        self.diagnostics.record_event(
            "WAKE_WORD",
            "Spoken wake word 'Adam' detected. Replying 'Yes, sir?'.",
            recognized_words="Adam",
            spoken_text="Yes, sir?"
        )
        self._speak_with_pipeline_protection("Yes, sir?")

    def _on_wake_command(self, command_text: str, raw_pcm: bytes):
        """
        Triggered when user speaks 'Adam, <command>' in one continuous breath.
        Skips the greeting, dispatches the command directly, and speaks verified outcome.
        """
        print(f"[Event] Spoken wake command confirmed in one breath: \"{command_text}\"")
        if self.followup_timer:
            self.followup_timer.cancel()

        if self.active_cancel_token:
            self.active_cancel_token.cancel()
        self.active_cancel_token = CancellationToken()

        self.diagnostics.record_event(
            "WAKE_COMMAND",
            f"Spoken wake command in one breath: \"{command_text}\"",
            recognized_words=command_text
        )
        self._execute_command_text(command_text, raw_pcm=raw_pcm)

    def _on_speech(self, raw_pcm_bytes: bytes):
        """Triggered when speech endpoint is reached (after trailing silence)."""
        threading.Thread(target=self._process_speech_turn, args=(raw_pcm_bytes,), daemon=True).start()

    def _on_interrupt(self):
        """Triggered when user speaks 'Adam, stop' during assistant speech playback."""
        print("[Event] Spoken interruption confirmed. Stopping playback immediately.")
        if self.active_cancel_token:
            self.active_cancel_token.cancel()
        UnifiedVoiceManager.stop()
        if self.pipeline:
            self.pipeline.set_mode(AudioMode.LISTENING)
            self._schedule_followup_sleep(seconds=15.0)

    def _speak_with_pipeline_protection(self, text: str):
        """
        Speaks text while putting the audio pipeline in SPEAKING mode,
        preventing Adam's own voice from triggering commands while preserving 'stop' interruption.
        Always restores LISTENING state in finally unless shutting down, muted, or sleeping.
        """
        if self.pipeline:
            self.pipeline.set_mode(AudioMode.SPEAKING)

        self.diagnostics.record_event("SPEECH_QUEUED", "Speech queued for playback.", spoken_text=text)
        try:
            UnifiedVoiceManager.speak(text, async_mode=False, cancel_token=self.active_cancel_token)
            self.diagnostics.record_event("SPEECH_PLAYBACK_COMPLETED", "Speech playback completed.")
        except Exception as e:
            safe_err = sanitize_error_message(e, fallback="Speech playback error.")
            print(f"[Voice Error]: {safe_err}")
            self.diagnostics.record_event("SPEECH_PLAYBACK_FAILED", safe_err)
        finally:
            # Allow room acoustic ring-down (80ms), then return to LISTENING if still active
            time.sleep(0.08)
            if self.running and self.pipeline and self.pipeline.mode not in (AudioMode.MUTED, AudioMode.STANDBY):
                self.pipeline.set_mode(AudioMode.LISTENING)
                self._schedule_followup_sleep(seconds=15.0)

    def _restore_listening_after_turn(self, seconds: float = 15.0):
        """Ensures audio mode never stays stranded in PROCESSING after errors, cancels, or typed turns."""
        if self.running and self.pipeline and self.pipeline.mode not in (AudioMode.MUTED, AudioMode.STANDBY):
            self.pipeline.set_mode(AudioMode.LISTENING)
            self._schedule_followup_sleep(seconds=seconds)

    def _process_speech_turn(self, raw_pcm_bytes: bytes):
        """Processes a spoken audio turn using the unified command handler."""
        if self.active_cancel_token:
            self.active_cancel_token.cancel()
        self.active_cancel_token = CancellationToken()

        print("[Event] Transcribing captured speech...")
        user_text = self.pipeline.transcribe_audio(raw_pcm_bytes)

        if not user_text:
            print("[Event] No recognizable speech detected.")
            self.diagnostics.record_event("TRANSCRIPTION_COMPLETED", "No intelligible speech recognized.")
            self._speak_with_pipeline_protection("Sorry, sir, I didn't catch that. Could you repeat it?")
            return

        self.diagnostics.record_event("TRANSCRIPTION_COMPLETED", "Speech transcribed.", recognized_words=user_text)
        self._execute_command_text(user_text, raw_pcm=raw_pcm_bytes)

    def _sync_history_snapshot(self) -> None:
        with self.history_lock:
            self.conversation_history = self.conversation.export_history()

    def _speak_reply_for_turn(self, message: str, *, is_typed: bool) -> None:
        if is_typed:
            UnifiedVoiceManager.speak(message, async_mode=True)
            if self.pipeline:
                self.pipeline.set_mode(AudioMode.LISTENING)
                self._schedule_followup_sleep(seconds=15.0)
        else:
            self._speak_with_pipeline_protection(message)

    @staticmethod
    def _extract_action_metadata(command_text: str) -> tuple:
        """Best-effort (action_name, target) extraction for entity memory & duplicate guard."""
        lower = normalize_command_text(command_text).lower().strip()
        m_folder = re.search(r"^open\s+(?:the\s+|my\s+)?folder\s+(.+)$", lower)
        if not m_folder:
            m_folder = re.search(r"^open\s+(?:the\s+|my\s+)?(downloads|documents|desktop|adam)(?:\s+folder)?$", lower)
        if m_folder:
            return "open_folder", m_folder.group(1).strip()
        m_search = re.search(r"^(?:find|search(?:\s+for)?|locate)\s+(?:the\s+|my\s+)?(?:file|document)\s+(.+)$", lower)
        if m_search:
            return "search_files", m_search.group(1).strip()
        m_file = re.search(r"^open\s+(?:the\s+|my\s+)?(?:file|document)\s+(.+)$", lower)
        if m_file:
            return "find_and_open_file", m_file.group(1).strip()
        m_vol = re.search(r"^(?:set\s+|turn\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$", lower)
        if m_vol:
            return "set_volume", m_vol.group(1)
        if re.search(r"^(?:mute|mute\s+audio|mute\s+volume|silence\s+audio)$", lower):
            return "mute_audio", "true"
        if re.search(r"^(?:unmute|unmute\s+audio|unmute\s+volume)$", lower):
            return "mute_audio", "false"
        m_app = re.search(r"^(?:open|launch|start|run|bring\s+up)\s+(.+?)(?:\s+for\s+me|\s+please)?$", lower)
        if m_app:
            return "launch_app", m_app.group(1).strip()
        if lower in APP_MAP:
            return "launch_app", lower
        return "desktop_command", lower

    def _record_tool_results_in_context(self, user_text: str, tool_results: list) -> None:
        """Records verified ToolRegistry outcomes and entities for follow-up references."""
        for tr in tool_results:
            data = getattr(tr, "data", None) or {}
            tname = str(getattr(tr, "tool_name", "") or "")
            ok = getattr(tr, "status", None) is not None and str(getattr(tr.status, "value", tr.status)) == "success"
            target = ""
            if tname == "search_files":
                matches = data.get("matches") or []
                if isinstance(matches, list) and matches and isinstance(matches[0], dict):
                    target = str(matches[0].get("name") or "")
                folder_val = data.get("folder")
                if folder_val and folder_val != "all":
                    self.conversation.record_entity("folder", str(folder_val))
            elif tname == "list_windows":
                wins = data.get("windows") or []
                if isinstance(wins, list) and wins and isinstance(wins[0], dict):
                    target = str(wins[0].get("title") or "")
            elif tname == "window_control":
                target = str(data.get("window") or "")
            elif tname == "open_folder":
                target = str(data.get("folder") or "")
            elif tname == "launch_app":
                target = str(data.get("app_name") or "")
            requires_conf = tname in ("lock_workstation",) or (
                tname == "window_control" and str(data.get("action", "")).lower() == "close"
            )
            self.conversation.record_action(
                user_text,
                action_name=tname,
                target=target,
                success=ok,
                replayable=not requires_conf,
                requires_confirmation=requires_conf,
            )

    def _execute_command_text(self, user_text: str, raw_pcm: Optional[bytes] = None, is_typed: bool = False) -> str:
        """
        Unified command execution engine:
        1. Classifies intent via ConversationManager (sleep, ambiguous, follow-up, multi-step, desktop, conversational).
        2. Dispatches unambiguous desktop tools with duplicate guard & records context.
        3. Queries conversational AI (ModelRouter: Gemini primary / Ollama fallback) with fresh bounded context.
        Returns the spoken response string.
        """
        print(f"[User]: \"{user_text}\"")
        self.diagnostics.record_event(
            "TRANSCRIBED" if not is_typed else "TYPED_COMMAND",
            f"Command: \"{user_text}\"",
            recognized_words=user_text
        )

        # Preserve any externally injected conversation turns (backward compatibility)
        with self.history_lock:
            self.conversation.sync_external_history(self.conversation_history)

        intent_info = self.conversation.classify_intent(user_text, known_apps=APP_MAP)
        self.diagnostics.record_event(
            "INTENT_CLASSIFIED",
            f"intent={intent_info.intent.value} confidence={intent_info.confidence} reason={intent_info.reason}",
        )

        # 1. Sleep Command Check
        if intent_info.intent == IntentType.SLEEP:
            print("[Event] Sleep phrase detected. Returning to standby.")
            msg = "Going to sleep, sir."
            self.conversation.clear_pending_clarification()
            self.conversation.record_turn("user", user_text, route="sleep")
            self.conversation.record_turn("assistant", msg, route="sleep")
            self._sync_history_snapshot()
            self.diagnostics.record_event(
                "ACTION_SELECTED", "Sleep Command",
                recognized_words=user_text, action_route="Sleep Command", result=msg, spoken_text=msg
            )
            UnifiedVoiceManager.speak(msg, cancel_token=self.active_cancel_token, async_mode=is_typed)
            if self.pipeline:
                self.pipeline.set_mode(AudioMode.STANDBY)
                self.pipeline.play_sleep_tone()
                self.diagnostics.record_event("RETURN_TO_STANDBY", "Sleep command completed. Returned to STANDBY.")
            return msg

        # 1b. Active multi-step plan cancel / resume / confirm controls
        if self.planner.is_plan_cancel_command(user_text):
            _, cancel_msg = self.planner.cancel_active_plan()
            self.conversation.record_turn("user", user_text, route="plan_cancel")
            self.conversation.record_turn("assistant", cancel_msg, route="plan_cancel")
            self._sync_history_snapshot()
            self.diagnostics.record_event("PLAN_CANCELLED", "Active task plan cancelled by user.")
            self._speak_reply_for_turn(cancel_msg, is_typed=is_typed)
            return cancel_msg

        if self.planner.is_plan_resume_command(user_text):
            norm_resume = normalize_command_text(user_text).lower().strip()
            explicit_confirm = ("confirm" in norm_resume) or norm_resume.startswith("yes")
            plan_loop = asyncio.new_event_loop()
            try:
                outcome = plan_loop.run_until_complete(
                    self.planner.resume_active_plan(
                        self.tool_registry,
                        confirm_paused_step=explicit_confirm,
                        cancel_token=self.active_cancel_token,
                    )
                )
            finally:
                plan_loop.close()
            if outcome is not None:
                if outcome.tool_results:
                    self._record_tool_results_in_context(user_text, outcome.tool_results)
                reply_msg = outcome.spoken_report
                self.conversation.record_turn("user", user_text, route="plan_resume")
                self.conversation.record_turn("assistant", reply_msg, route="plan_resume")
                self._sync_history_snapshot()
                self.diagnostics.record_event(
                    "PLAN_RESUMED",
                    f"done={len(outcome.completed_steps)} failed={len(outcome.failed_steps)} skipped={len(outcome.skipped_steps)} cancelled={len(outcome.cancelled_steps)}",
                )
                self._speak_reply_for_turn(reply_msg, is_typed=is_typed)
                return reply_msg

        # 1c. Explicit user-controlled memory commands (separate from desktop tools & model routing)
        mem_cmd = self.memory.handle_command(user_text)
        if mem_cmd.handled:
            mem_reply = mem_cmd.spoken_reply
            self.conversation.record_turn("user", user_text, route=f"memory:{mem_cmd.action}")
            self.conversation.record_turn("assistant", mem_reply, route=f"memory:{mem_cmd.action}")
            self._sync_history_snapshot()
            self.diagnostics.record_event(
                "MEMORY_COMMAND",
                f"action={mem_cmd.action} success={mem_cmd.success} confirm={mem_cmd.requires_confirmation}",
                action_route=f"MemoryManager ({mem_cmd.action})",
            )
            self._speak_reply_for_turn(mem_reply, is_typed=is_typed)
            return mem_reply

        # 1d. Explicit productivity commands (reminders, daily planner, preview/confirm file organization)
        prod_cmd = self.productivity.handle_command(user_text)
        if prod_cmd.handled:
            prod_reply = prod_cmd.spoken_reply
            self.conversation.record_turn("user", user_text, route=f"productivity:{prod_cmd.action}")
            self.conversation.record_turn("assistant", prod_reply, route=f"productivity:{prod_cmd.action}")
            self._sync_history_snapshot()
            self.diagnostics.record_event(
                "PRODUCTIVITY_COMMAND",
                f"action={prod_cmd.action} success={prod_cmd.success} confirm={prod_cmd.requires_confirmation}",
                action_route=f"ProductivityManager ({prod_cmd.action})",
            )
            self._speak_reply_for_turn(prod_reply, is_typed=is_typed)
            return prod_reply

        # 1e. Explicit developer-assistant commands (project inspection, AST, restricted pytest, diff edits, safe Git)
        dev_cmd = self.developer.handle_command(user_text, cancel_token=self.active_cancel_token)
        if dev_cmd.handled:
            dev_reply = dev_cmd.spoken_reply
            if dev_cmd.model_prompt and not (self.active_cancel_token and self.active_cancel_token.is_cancelled):
                synth_loop = asyncio.new_event_loop()
                try:
                    synth_text, _ = synth_loop.run_until_complete(
                        self.model_router.run_with_tools(
                            [{"role": "user", "content": dev_cmd.model_prompt}],
                            IdentityManager.build_system_prompt(),
                            self.tool_registry,
                            cancel_token=self.active_cancel_token,
                            max_tool_calls=0,
                            timeout_seconds=30.0,
                        )
                    )
                    if synth_text:
                        dev_reply = clean_text_for_speech(synth_text)
                except Exception:
                    pass
                finally:
                    synth_loop.close()
            self.conversation.record_turn("user", user_text, route=f"developer:{dev_cmd.action}")
            self.conversation.record_turn("assistant", dev_reply, route=f"developer:{dev_cmd.action}")
            self._sync_history_snapshot()
            self.diagnostics.record_event(
                "DEVELOPER_COMMAND",
                f"action={dev_cmd.action} success={dev_cmd.success} confirm={dev_cmd.requires_confirmation}",
                action_route=f"DeveloperAssistant ({dev_cmd.action})",
            )
            self._speak_reply_for_turn(dev_reply, is_typed=is_typed)
            return dev_reply

        # 2. Ambiguous Request -> ask a short clarification; NEVER execute a tool on uncertain intent
        if intent_info.intent == IntentType.AMBIGUOUS and intent_info.clarification_question:
            clarification = intent_info.clarification_question
            print(f"[Adam Clarification]: \"{clarification}\"")
            self.conversation.record_turn("user", user_text, route="clarification")
            self.conversation.record_turn("assistant", clarification, route="clarification")
            self._sync_history_snapshot()
            self.diagnostics.record_event(
                "ACTION_SELECTED",
                f"Clarification ({intent_info.reason})",
                recognized_words=user_text,
                action_route="Clarification",
                result=clarification,
                spoken_text=clarification,
            )
            self._speak_reply_for_turn(clarification, is_typed=is_typed)
            return clarification

        # 3. Follow-up Reference requiring confirmation (e.g. "close it") -> never execute silently
        if intent_info.intent == IntentType.FOLLOWUP_REFERENCE and intent_info.requires_confirmation:
            target_cmd = intent_info.resolved_command or "that action"
            msg = f"That needs your confirmation first, sir. Please say '{target_cmd}' explicitly if you'd like me to proceed."
            self.conversation.record_turn("user", user_text, route="confirmation_required")
            self.conversation.record_turn("assistant", msg, route="confirmation_required")
            self._sync_history_snapshot()
            self.diagnostics.record_event(
                "ACTION_BLOCKED",
                f"Follow-up action requires confirmation ({intent_info.reason})",
                recognized_words=user_text,
                action_route="Confirmation Gate",
                result=msg,
                spoken_text=msg,
            )
            self._speak_reply_for_turn(msg, is_typed=is_typed)
            return msg

        # 4. Desktop Tools (Upfront Regex Fast Path — skipped for MULTI_STEP so ModelRouter coordinates)
        effective_command = (
            intent_info.resolved_command
            if intent_info.resolved_command
            and (
                intent_info.intent == IntentType.FOLLOWUP_REFERENCE
                or intent_info.reason.startswith("clarification_resolved:")
            )
            else user_text
        )
        if intent_info.intent != IntentType.MULTI_STEP:
            action_name, action_target = self._extract_action_metadata(effective_command)
            if (
                intent_info.intent in (IntentType.DESKTOP_COMMAND, IntentType.FOLLOWUP_REFERENCE)
                and not intent_info.is_explicit_replay
                and action_name != "desktop_command"
                and self.conversation.is_duplicate_action(action_name, action_target)
            ):
                dup_msg = "I just ran that a moment ago, sir. Say 'do the same again' if you'd like me to repeat it."
                print(f"[Duplicate Action Skipped]: {action_name} ({action_target})")
                self.conversation.record_turn("user", user_text, route="duplicate_guard")
                self.conversation.record_turn("assistant", dup_msg, route="duplicate_guard")
                self._sync_history_snapshot()
                self.diagnostics.record_event(
                    "ACTION_SKIPPED_DUPLICATE",
                    f"Skipped duplicate action '{action_name}'",
                    recognized_words=user_text,
                    action_route="Duplicate Guard",
                    result=dup_msg,
                    spoken_text=dup_msg,
                )
                self._speak_reply_for_turn(dup_msg, is_typed=is_typed)
                return dup_msg

            desktop_result = dispatch_desktop_command(effective_command)
            if desktop_result is not None:
                success, response_msg = desktop_result
                print(f"[Tool Response]: \"{response_msg}\"")
                self.conversation.record_turn("user", user_text, route=f"desktop:{action_name}")
                self.conversation.record_turn(
                    "assistant",
                    response_msg,
                    route=f"desktop:{action_name}",
                    metadata={"success": bool(success)},
                )
                self.conversation.record_action(
                    effective_command,
                    action_name=action_name,
                    target=action_target,
                    success=bool(success),
                    replayable=True,
                )
                self._sync_history_snapshot()
                self._speak_reply_for_turn(response_msg, is_typed=is_typed)
                return response_msg

        # 4b. Multi-Step Task Planning (executes strictly through ToolRegistry; falls through to ModelRouter if unstructured)
        if intent_info.intent == IntentType.MULTI_STEP and inspect.iscoroutinefunction(getattr(self.tool_registry, "execute", None)):
            plan = self.planner.build_plan(user_text, self.tool_registry)
            if plan is not None:
                if plan.missing_info_question:
                    q = plan.missing_info_question
                    self.conversation.record_turn("user", user_text, route="plan_clarification")
                    self.conversation.record_turn("assistant", q, route="plan_clarification")
                    self._sync_history_snapshot()
                    self.diagnostics.record_event("PLAN_CLARIFICATION", "Multi-step plan awaiting missing information.")
                    self._speak_reply_for_turn(q, is_typed=is_typed)
                    return q

                plan_loop = asyncio.new_event_loop()
                try:
                    outcome = plan_loop.run_until_complete(
                        self.planner.execute_plan(
                            plan,
                            self.tool_registry,
                            cancel_token=self.active_cancel_token,
                        )
                    )
                finally:
                    plan_loop.close()

                if outcome.tool_results:
                    self._record_tool_results_in_context(user_text, outcome.tool_results)

                final_reply = outcome.spoken_report
                if outcome.needs_model_synthesis and not (self.active_cancel_token and self.active_cancel_token.is_cancelled):
                    compact_results = "\n".join(
                        f"- Step {s.step_id} ({s.description}): {s.result_summary}"
                        for s in outcome.plan.steps
                        if not s.needs_synthesis
                    )[:1200]
                    synth_messages = [
                        {
                            "role": "user",
                            "content": f"{user_text}\nVerified tool results:\n{compact_results}\nSummarize concisely as Adam addressing the user as sir.",
                        }
                    ]
                    synth_loop = asyncio.new_event_loop()
                    try:
                        synth_text, _ = synth_loop.run_until_complete(
                            self.model_router.run_with_tools(
                                synth_messages,
                                IdentityManager.build_system_prompt(),
                                self.tool_registry,
                                cancel_token=self.active_cancel_token,
                                max_tool_calls=0,
                                timeout_seconds=30.0,
                            )
                        )
                        if synth_text:
                            final_reply = clean_text_for_speech(synth_text)
                    except Exception:
                        pass
                    finally:
                        synth_loop.close()

                self.conversation.record_turn("user", user_text, route="multi_step_plan")
                self.conversation.record_turn("assistant", final_reply, route="multi_step_plan")
                self._sync_history_snapshot()
                self.diagnostics.record_event(
                    "PLAN_EXECUTED",
                    f"plan={outcome.plan.plan_id} done={len(outcome.completed_steps)} failed={len(outcome.failed_steps)} skipped={len(outcome.skipped_steps)} cancelled={len(outcome.cancelled_steps)} awaiting={outcome.awaiting_confirmation_step}",
                    recognized_words=user_text,
                    action_route="TaskPlanner",
                    result=final_reply,
                    spoken_text=final_reply,
                )
                self._speak_reply_for_turn(final_reply, is_typed=is_typed)
                return final_reply

        # 5. Conversational AI / Multi-Step Path (Native Function Calling via ToolRegistry)
        self.conversation.record_turn("user", user_text, route=intent_info.intent.value)
        context_messages = self.conversation.get_context_messages(max_messages=10)
        self._sync_history_snapshot()

        try:
            sys_prompt = IdentityManager.build_system_prompt()
            mem_context = self.memory.build_prompt_context(user_text)
            if mem_context:
                sys_prompt = f"{sys_prompt}\n\n{mem_context}"
            self.diagnostics.record_event("MODEL_REQUEST_STARTED", "Routing request through ModelRouter.")
            model_t0 = time.monotonic()
            loop = asyncio.new_event_loop()
            try:
                ai_text, tool_results = loop.run_until_complete(
                    self.model_router.run_with_tools(
                        context_messages,
                        sys_prompt,
                        self.tool_registry,
                        cancel_token=self.active_cancel_token,
                        max_tool_calls=3,
                        timeout_seconds=30.0,
                    )
                )
            finally:
                loop.close()
            model_elapsed_ms = (time.monotonic() - model_t0) * 1000.0

            if self.active_cancel_token and self.active_cancel_token.is_cancelled:
                self._restore_listening_after_turn(seconds=15.0)
                return ""

            router_status = self.model_router.get_status()
            last_prov = router_status.get("last_provider_used") or router_status.get("primary_provider", "unknown")
            model_label = f"{last_prov} ({self.model_router.model_name})"
            self.diagnostics.record_event(
                "MODEL_REQUEST_COMPLETED",
                f"provider={last_prov} duration_ms={model_elapsed_ms:.0f} tools={len(tool_results)}",
            )

            if tool_results:
                executed_names = ", ".join(tr.tool_name for tr in tool_results)
                print(f"[Native Tools Executed]: {executed_names}")
                self._record_tool_results_in_context(user_text, tool_results)

            if not ai_text:
                if tool_results:
                    ai_text = tool_results[-1].spoken_summary
                else:
                    ai_text = "I received your question, sir, but had trouble generating a reply."

            # Safety net: if a non-function-calling adapter emits a legacy JSON action block,
            # route it through the unified ToolRegistry (never bypassing central validation/permissions).
            action_data = extract_structured_action(ai_text) if not tool_results else None
            if action_data is not None:
                action_name, params, preamble, raw_json = action_data
                print(f"[Tool Detected in Model Stream]: {action_name}")
                self.diagnostics.record_event(
                    "STRUCTURED_TOOL_CALL",
                    f"Extracted action '{action_name}'. Suppressing raw JSON from speech.",
                    recognized_words=user_text,
                    action_route=f"Structured Action ({action_name})",
                    result=raw_json
                )
                reg_name, reg_params = self._map_legacy_action_to_registry(action_name, params)
                reg_loop = asyncio.new_event_loop()
                try:
                    reg_res = reg_loop.run_until_complete(
                        self.tool_registry.execute(
                            reg_name,
                            reg_params,
                            cancel_token=self.active_cancel_token,
                        )
                    )
                finally:
                    reg_loop.close()
                self._record_tool_results_in_context(user_text, [reg_res])
                spoken_reply = reg_res.spoken_summary
                print(f"[Adam Spoken]: \"{spoken_reply}\"")
                self.conversation.record_turn("assistant", spoken_reply, route=f"structured_tool:{reg_name}")
                self._sync_history_snapshot()
                self._speak_reply_for_turn(spoken_reply, is_typed=is_typed)
                return spoken_reply

            # Pure conversational answer or grounded post-tool natural-language reply
            clean_reply = clean_text_for_speech(ai_text)
            print(f"[Adam Spoken]: \"{clean_reply}\"")
            self.conversation.record_turn(
                "assistant",
                clean_reply,
                route="ai_with_tools" if tool_results else "conversational",
            )
            self._sync_history_snapshot()

            route_label = (
                f"Conversational AI + Tools ({', '.join(tr.tool_name for tr in tool_results)})"
                if tool_results
                else "Conversational AI"
            )
            self.diagnostics.record_event(
                "ACTION_SELECTED", f"{route_label} [{model_label}]",
                recognized_words=user_text, action_route=route_label, result=clean_reply, spoken_text=clean_reply
            )
            self._speak_reply_for_turn(clean_reply, is_typed=is_typed)
            return clean_reply

        except asyncio.CancelledError:
            self._restore_listening_after_turn(seconds=15.0)
            return ""

        except Exception as e:
            err_msg = sanitize_error_message(
                e,
                fallback="I had trouble processing that right now, sir.",
                service_name="the language model",
            )
            print(f"[Error]: {err_msg}")
            self.conversation.record_turn("assistant", err_msg, route="error")
            self._sync_history_snapshot()
            self.diagnostics.record_event("ACTION_ERROR", "Model/execution error", recognized_words=user_text, action_route="Conversational AI", result=err_msg, spoken_text=err_msg)
            if is_typed:
                try:
                    UnifiedVoiceManager.speak(err_msg, async_mode=True)
                except Exception:
                    pass
                self._restore_listening_after_turn(seconds=15.0)
            else:
                self._speak_with_pipeline_protection(err_msg)
            return err_msg

    @staticmethod
    def _map_legacy_action_to_registry(action_name: str, params: Dict) -> tuple:
        """Maps legacy JSON action aliases onto unified ToolRegistry names without silent defaults."""
        act = str(action_name or "").strip().lower()
        p = dict(params) if isinstance(params, dict) else {}
        if act in ("open_app", "open"):
            return "launch_app", p
        if act == "volume":
            return "set_volume", p
        if act == "mute":
            return "mute_audio", {"mute": True}
        if act == "unmute":
            return "mute_audio", {"mute": False}
        if act in ("find_file", "open_file", "search_file"):
            return "find_and_open_file", p
        return act, p

    def _schedule_followup_sleep(self, seconds: float = 15.0):
        """If user does not speak within window, returns smoothly to standby."""
        if self.followup_timer:
            self.followup_timer.cancel()

        def _do_sleep():
            if self.pipeline and self.pipeline.mode == AudioMode.LISTENING:
                print(f"[Daemon] Follow-up window ({seconds}s) ended. Returning to standby.")
                self.diagnostics.record_event("FOLLOWUP_TIMEOUT", f"Silence timeout ({seconds}s) expired. Returning to STANDBY.")
                self.pipeline.set_mode(AudioMode.STANDBY)
                self.pipeline.play_sleep_tone()

        self.followup_timer = threading.Timer(seconds, _do_sleep)
        self.followup_timer.daemon = True
        self.followup_timer.start()

    # -------------------------------------------------------------------------
    # IPC Control Socket Server
    # -------------------------------------------------------------------------

    def _start_ipc_server(self):
        try:
            self.ipc_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.ipc_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.ipc_server.bind((IPC_HOST, IPC_PORT))
            self.ipc_server.listen(5)
            self.ipc_thread = threading.Thread(target=self._ipc_listen_loop, daemon=True, name="ADAM_IPCServer")
            self.ipc_thread.start()
        except Exception as e:
            print(f"[Daemon] Could not bind IPC server to port {IPC_PORT}: {e}")

    def _ipc_listen_loop(self):
        while self.running:
            try:
                conn, _ = self.ipc_server.accept()
                threading.Thread(target=self._handle_ipc_client, args=(conn,), daemon=True).start()
            except Exception:
                break

    def _handle_ipc_client(self, conn: socket.socket):
        try:
            conn.settimeout(10.0)
            message = recv_framed_json(conn)
            if not message:
                return

            # Enforce constant-time local IPC token authentication
            if not verify_ipc_token(message.get("token"), self._ipc_token):
                send_framed_json(conn, {"error": "UNAUTHORIZED", "message": "Invalid IPC authentication token."})
                return

            cmd = str(message.get("cmd", "")).upper().strip()
            arg = str(message.get("arg", "")).strip()

            response = {"status": "ok"}

            if cmd == "STATUS":
                summary = self.diagnostics.get_last_action_summary()
                response = {
                    "running": self.running,
                    "mode": self.pipeline.mode if self.pipeline else "unknown",
                    "wake_trigger": Settings.WAKE_TRIGGER,
                    "muted": self.pipeline.is_muted() if self.pipeline else False,
                    "active_voice": UnifiedVoiceManager.get_active_voice_description(),
                    "workstation_locked": is_workstation_locked(),
                    "history_turns": len(self.conversation_history) // 2,
                    "last_heard_speech": summary["last_words"],
                    "last_route": summary["last_route"],
                    "last_result": summary["last_result"],
                    "last_spoken": summary["last_spoken"],
                    "tracing_enabled": self.diagnostics.is_tracing_enabled(),
                    "sensitive_logging": self.diagnostics.is_sensitive_logging_enabled(),
                    "connectors": PermissionsManager.get_connectors(),
                    "connector_health": self.tool_registry.get_connector_health(),
                    "model_router": self.model_router.get_status(),
                    "audio_health": self.pipeline.get_live_audio_stats() if self.pipeline else None,
                }

            elif cmd == "DIAG":
                sub = arg.upper()
                if sub in ("CLEAR", "--CLEAR"):
                    cnt = self.diagnostics.clear()
                    response = {"status": "ok", "message": f"Cleared {cnt} diagnostic records."}
                elif sub == "ON":
                    self.diagnostics.set_tracing_enabled(True)
                    response = {"status": "ok", "message": "Diagnostic troubleshooting trace ENABLED."}
                elif sub == "OFF":
                    self.diagnostics.set_tracing_enabled(False)
                    response = {"status": "ok", "message": "Diagnostic troubleshooting trace DISABLED."}
                elif sub == "SENSITIVE ON":
                    self.diagnostics.set_sensitive_logging(True)
                    response = {"status": "ok", "message": "Sensitive content logging temporarily ENABLED (remember to clear/disable afterward)."}
                elif sub == "SENSITIVE OFF":
                    self.diagnostics.set_sensitive_logging(False)
                    response = {"status": "ok", "message": "Sensitive content logging DISABLED (transcripts redacted)."}
                else:
                    response = {
                        "status": "ok",
                        "records": self.diagnostics.get_records(),
                        "tracing_enabled": self.diagnostics.is_tracing_enabled(),
                        "sensitive_logging": self.diagnostics.is_sensitive_logging_enabled(),
                    }

            elif cmd == "MUTE":
                if self.pipeline:
                    self.pipeline.mute()
                response["message"] = "Microphone muted."

            elif cmd == "UNMUTE":
                if self.pipeline:
                    self.pipeline.unmute()
                response["message"] = "Microphone unmuted."

            elif cmd == "SLEEP":
                if self.pipeline:
                    self.pipeline.set_mode(AudioMode.STANDBY)
                    self.pipeline.play_sleep_tone()
                response["message"] = "Adam returned to standby."

            elif cmd == "WAKE":
                if self.pipeline:
                    self._on_wake_only()
                response["message"] = "Adam woken manually with 'Yes, sir?'."

            elif cmd == "ASK":
                reply = self._process_text_ask(arg)
                response["response"] = reply
                response["message"] = f"Processed: {arg}"

            elif cmd == "PROBE":
                if self.pipeline:
                    response = {"status": "ok", "telemetry": self.pipeline.get_live_audio_stats()}
                else:
                    response = {"status": "error", "message": "Audio pipeline is not running."}

            elif cmd == "VOICE_SAMPLE":
                tokens = arg.split()
                vkey = tokens[0] if tokens else "guy"
                sidx = int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 0
                msg = UnifiedVoiceManager.play_sample(vkey, sidx)
                response = {"status": "ok", "message": msg}

            elif cmd in ("VOICE", "SET_VOICE"):
                tokens = arg.split()
                target = tokens[0].lower() if tokens else "edge_tts"
                vname = tokens[1] if len(tokens) > 1 else None

                if target in ("guy", "ryan", "christopher"):
                    if target == "guy":
                        vname = "en-US-GuyNeural"
                    elif target == "ryan":
                        vname = "en-GB-RyanNeural"
                    elif target == "christopher":
                        vname = "en-US-ChristopherNeural"
                    target = "edge_tts"

                if target in ("edge_tts", "elevenlabs", "windows_tts", "windows_sapi"):
                    UnifiedVoiceManager.set_active_provider(target, vname)
                    response = {
                        "status": "ok",
                        "active_voice": UnifiedVoiceManager.get_active_voice_description(),
                        "provider": target,
                        "voice_name": vname or Settings.EDGE_TTS_VOICE
                    }
                else:
                    response = {"error": "Usage: VOICE guy | ryan | edge_tts | elevenlabs | windows_tts"}

            elif cmd == "QUIT":
                send_framed_json(conn, {"status": "ok", "message": "Stopping ADAM daemon..."})
                conn.close()
                self.shutdown()
                return

            send_framed_json(conn, response)
        except Exception as e:
            try:
                safe_err = sanitize_error_message(e, fallback="IPC request failed.")
                send_framed_json(conn, {"error": safe_err})
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _process_text_ask(self, text: str) -> str:
        """Processes a typed query or desktop command using the unified handler."""
        print(f"\n[Typed Query]: \"{text}\"")
        return self._execute_command_text(text, is_typed=True)


def main():
    daemon = AdamDaemon()
    daemon.start()


if __name__ == "__main__":
    main()
