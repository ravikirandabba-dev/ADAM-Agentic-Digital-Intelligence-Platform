"""
Phase 2B Tests: Microphone Reliability + Continuous Voice Conversation.
All tests are deterministic and fully mocked (no real microphone, no live Gemini/Ollama).
"""

import asyncio
import queue
import threading
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import adam_ctl
from adam_daemon import AdamDaemon
from adam.audio import AudioMode, BLOCK_SIZE, UnifiedAudioPipeline
from adam.diagnostics import DiagnosticTracker
from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.registry import ToolRegistry
from adam.integrations.results import ToolResult
from adam.model_router import ModelRouter
from adam.models import BaseConversationModel
from adam.voice import CancellationToken


class _FakeInputStream:
    """Minimal PortAudio InputStream double supporting active/stopped/finished_callback."""

    def __init__(self, *, samplerate, channels, dtype, blocksize, callback, finished_callback=None):
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.callback = callback
        self.finished_callback = finished_callback
        self.active = False
        self.stopped = True
        self.closed = False
        self.started_count = 0

    def start(self):
        self.active = True
        self.stopped = False
        self.started_count += 1

    def stop(self):
        self.active = False
        self.stopped = True

    def close(self):
        self.closed = True
        self.active = False
        self.stopped = True

    def push_frame(self, value: int = 0, status=None):
        arr = np.full((self.blocksize, 1), value, dtype=np.int16)
        self.callback(arr, self.blocksize, None, status)


class _FakeProvider(BaseConversationModel):
    def __init__(self, reply: str = "Here's your answer, sir."):
        self.reply = reply
        self.calls: List[List[Dict[str, str]]] = []
        self.side_effect: Any = None

    @property
    def provider_name(self) -> str:
        return "FakePrimary"

    def is_configured(self) -> bool:
        return True

    async def stream_response(self, messages, system_instruction, cancel_token=None):
        yield self.reply

    async def run_with_tools(self, messages, system_instruction, registry, cancel_token=None, max_tool_calls=3, timeout_seconds=30.0):
        self.calls.append(list(messages))
        if callable(self.side_effect):
            return await self.side_effect(messages=messages, registry=registry, cancel_token=cancel_token)
        if isinstance(self.side_effect, BaseException):
            raise self.side_effect
        return self.reply, []


def _make_pipeline_with_fake_vosk():
    fake_wake = MagicMock()
    fake_wake.model = object()
    fake_wake.last_heard_text = ""
    fake_wake.last_rejection_reason = "Listening for 'Adam'"
    fake_wake.last_event_label = "STANDBY"
    fake_wake.last_rms = 10.0
    fake_wake.last_peak = 20.0
    fake_wake.process_frame.return_value = None

    with patch("adam.audio.WakeWordDetector", return_value=fake_wake) as wake_ctor:
        pipe = UnifiedAudioPipeline()
    pipe._recovery_base_backoff_seconds = 0.01
    return pipe, fake_wake, wake_ctor


def _make_daemon(provider: Optional[_FakeProvider] = None, registry: Optional[ToolRegistry] = None) -> AdamDaemon:
    prov = provider if provider is not None else _FakeProvider()
    router = ModelRouter(primary=prov, fallback=None, fallback_enabled=False)
    with patch("adam_daemon.ModelRouter", return_value=router), \
         patch("adam_daemon.build_default_registry", return_value=registry if registry is not None else ToolRegistry()):
        daemon = AdamDaemon()
    daemon.diagnostics.clear()
    daemon.active_cancel_token = CancellationToken()
    return daemon


# -----------------------------------------------------------------------------
# PART H — Microphone reliability tests
# -----------------------------------------------------------------------------

def test_normal_stream_startup_and_frames_advancing():
    diag = DiagnosticTracker.get_instance()
    diag.clear()
    created_streams: List[_FakeInputStream] = []

    def _stream_factory(**kwargs):
        s = _FakeInputStream(**kwargs)
        created_streams.append(s)
        return s

    pipe, _wake, _ctor = _make_pipeline_with_fake_vosk()
    with patch("adam.audio.sd.query_devices", return_value={"name": "Realtek Mic", "index": 1}), \
         patch("adam.audio.sd.InputStream", side_effect=_stream_factory):
        pipe.start()
        try:
            assert len(created_streams) == 1
            s = created_streams[0]
            assert s.samplerate == 16000 and s.channels == 1 and s.dtype == "int16"
            assert s.finished_callback is not None

            s.push_frame(10)
            s.push_frame(20)
            stats = pipe.get_live_audio_stats()
            assert stats["stream_active"] is True
            assert stats["stream_stopped"] is False
            assert stats["worker_alive"] is True
            assert stats["frame_count"] == 2
            assert stats["last_frame_age_s"] is not None and stats["last_frame_age_s"] < 2.0
            assert stats["callback_error_count"] == 0
            assert stats["stream_reopen_count"] == 0
            assert any(r["event"] == "MIC_STREAM_STARTED" for r in diag.get_records())
        finally:
            pipe.stop()


def test_callback_status_error_recorded_outside_realtime_callback():
    diag = DiagnosticTracker.get_instance()
    diag.clear()
    pipe, _wake, _ = _make_pipeline_with_fake_vosk()
    pipe._running = True
    s = _FakeInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=BLOCK_SIZE, callback=pipe._audio_callback)
    s.start()
    pipe._stream = s

    # Real-time callback must record metadata without blocking
    s.push_frame(5, status="input overflow")
    assert pipe._callback_error_count == 1
    assert "overflow" in pipe._last_portaudio_status.lower()
    assert pipe._pending_status_alert == "input overflow"


def test_unexpected_finish_stall_recovery_and_no_vosk_reload():
    diag = DiagnosticTracker.get_instance()
    diag.clear()
    created: List[_FakeInputStream] = []

    def _stream_factory(**kwargs):
        s = _FakeInputStream(**kwargs)
        created.append(s)
        # Simulate new stream immediately delivering frames on recovery
        if len(created) >= 2:
            def _emit_soon():
                time.sleep(0.05)
                if not s.closed:
                    s.push_frame(15)
            threading.Thread(target=_emit_soon, daemon=True).start()
        return s

    pipe, fake_wake, wake_ctor = _make_pipeline_with_fake_vosk()
    with patch("adam.audio.sd.query_devices", return_value={"name": "Realtek Mic", "index": 1}), \
         patch("adam.audio.sd.InputStream", side_effect=_stream_factory):
        pipe.start()
        try:
            # Queue a stale frame before recovery — must be flushed!
            pipe._queue.put_nowait(np.zeros((BLOCK_SIZE, 1), dtype=np.int16))
            # Simulate PortAudio finished_callback firing unexpectedly
            created[0].active = False
            created[0].finished_callback()
            assert pipe._stream_finished_unexpectedly is True

            ok = pipe._recover_stream("finished_unexpectedly")
            assert ok is True
            assert len(created) == 2
            assert created[0].closed is True
            assert pipe._stream_reopen_count == 1
            assert pipe._consecutive_recovery_failures == 0
            assert pipe._last_recovery_time is not None
            # Vosk model was NEVER reloaded during recovery
            assert wake_ctor.call_count == 1
            assert fake_wake.reset.called
            evts = [r["event"] for r in diag.get_records()]
            assert "MIC_STREAM_RECOVERY_STARTED" in evts
            assert "MIC_STREAM_RECOVERED" in evts
        finally:
            pipe.stop()


def test_stall_detection_recovery_failure_and_exponential_backoff():
    diag = DiagnosticTracker.get_instance()
    diag.clear()
    pipe, _wake, _ = _make_pipeline_with_fake_vosk()
    pipe._running = True
    pipe._recovery_base_backoff_seconds = 0.01
    pipe.max_recovery_backoff_seconds = 0.05

    with patch("adam.audio.sd.query_devices", return_value={"name": "Realtek Mic", "index": 1}), \
         patch("adam.audio.sd.InputStream", side_effect=OSError("device busy")):
        assert pipe._recover_stream("frame_stall") is False
        assert pipe._consecutive_recovery_failures == 1
        assert pipe._recover_stream("frame_stall") is False
        assert pipe._consecutive_recovery_failures == 2

    evts = [r["event"] for r in diag.get_records()]
    assert evts.count("MIC_STREAM_RECOVERY_FAILED") == 2


def test_backoff_calculation_caps_at_30_seconds():
    pipe, _wake, _ = _make_pipeline_with_fake_vosk()
    pipe._recovery_base_backoff_seconds = 1.0
    pipe.max_recovery_backoff_seconds = 30.0
    waits: List[float] = []

    def _capture_wait(timeout=None):
        waits.append(timeout)
        return True  # abort immediately to avoid sleeping

    pipe._running = True
    pipe._consecutive_recovery_failures = 10  # attempt 11 -> capped at 30s
    with patch.object(pipe._stop_event, "wait", side_effect=_capture_wait):
        assert pipe._recover_stream("frame_stall") is False
    assert waits == [30.0]


def test_no_duplicate_recovery_and_mute_skips_recovery():
    pipe, _wake, _ = _make_pipeline_with_fake_vosk()
    pipe._running = True

    # Hold _recovery_lock -> concurrent recovery call returns False immediately
    assert pipe._recovery_lock.acquire(blocking=False)
    try:
        assert pipe._recover_stream("frame_stall") is False
    finally:
        pipe._recovery_lock.release()

    # Muted state never triggers recovery
    pipe.mute()
    assert pipe._recover_stream("frame_stall") is False


def test_shutdown_interrupts_recovery_and_stops_worker():
    pipe, _wake, _ = _make_pipeline_with_fake_vosk()
    pipe._running = True
    pipe._consecutive_recovery_failures = 3  # triggers backoff wait
    pipe._recovery_base_backoff_seconds = 5.0

    result = {"val": None}
    t = threading.Thread(target=lambda: result.__setitem__("val", pipe._recover_stream("frame_stall")))
    t.start()
    time.sleep(0.05)
    pipe.stop()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert result["val"] is False


def test_worker_termination_detected_and_restarted_by_watchdog():
    diag = DiagnosticTracker.get_instance()
    diag.clear()
    pipe, _wake, wake_ctor = _make_pipeline_with_fake_vosk()
    s = _FakeInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=BLOCK_SIZE, callback=pipe._audio_callback)
    s.start()
    pipe._stream = s
    pipe._running = True
    pipe._last_frame_monotonic = time.monotonic()

    # Dead worker thread
    pipe._thread = threading.Thread(target=lambda: None)
    pipe._thread.start()
    pipe._thread.join()
    assert not pipe._thread.is_alive()

    # Run one watchdog tick via stop_event wait returning False once, then True
    calls = {"n": 0}
    def _one_tick(timeout=None):
        calls["n"] += 1
        return calls["n"] > 1

    with patch.object(pipe._stop_event, "wait", side_effect=_one_tick):
        pipe._watchdog_loop()
    try:
        assert pipe._thread is not None and pipe._thread.is_alive()
        assert wake_ctor.call_count == 1
        assert any(r["event"] == "MIC_WORKER_STOPPED" for r in diag.get_records())
    finally:
        pipe.stop()


# -----------------------------------------------------------------------------
# PART H — Continuous conversation & status tests
# -----------------------------------------------------------------------------

def test_wake_acknowledgement_and_first_command_captured():
    prov = _FakeProvider(reply="Opening Notepad now, sir.")
    daemon = _make_daemon(provider=prov)
    daemon.running = True
    daemon.pipeline = MagicMock()
    daemon.pipeline.mode = AudioMode.STANDBY
    daemon.pipeline.set_mode.side_effect = lambda m: setattr(daemon.pipeline, "mode", m)
    daemon.pipeline.transcribe_audio.return_value = "Open Notepad"

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak, \
         patch("adam_daemon.dispatch_desktop_command", return_value=(True, "I've opened Notepad, sir.")):
        daemon._on_wake_only()
        assert mock_speak.call_args_list[0][0][0] == "Yes, sir?"
        # After acknowledgement finishes, mode transitions cleanly to LISTENING
        assert daemon.pipeline.set_mode.call_args_list[-1][0][0] == AudioMode.LISTENING

        # First spoken command immediately after acknowledgement is transcribed & executed
        daemon._process_speech_turn(b"\x01" * 8000)
        assert mock_speak.call_args_list[-1][0][0] == "I've opened Notepad, sir."


def test_question_followup_context_and_clarification_on_empty_transcript():
    prov = _FakeProvider()
    daemon = _make_daemon(provider=prov)
    daemon.running = True
    daemon.pipeline = MagicMock()
    daemon.pipeline.mode = AudioMode.LISTENING

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        # Turn 1: normal question
        prov.reply = "That's one hundred, sir."
        r1 = daemon._execute_command_text("What is 25 times 4?", is_typed=True)
        assert r1 == "That's one hundred, sir."

        # Turn 2: follow-up retains previous turn context
        prov.reply = "That's fifty, sir."
        r2 = daemon._execute_command_text("What is half of that?", is_typed=True)
        assert r2 == "That's fifty, sir."
        assert len(prov.calls[-1]) >= 3
        assert "25 times 4" in prov.calls[-1][0]["content"]

        # Unintelligible speech asks concisely for clarification instead of going silent
        daemon.pipeline.transcribe_audio.return_value = None
        daemon._process_speech_turn(b"\x01" * 8000)
        spoken = mock_speak.call_args_list[-1][0][0]
        assert "didn't catch that" in spoken.lower()
        assert "sir" in spoken.lower()


def test_tool_failure_honest_response_and_speech_failure_restores_listening():
    reg = ToolRegistry()
    reg.register(ToolSpec(
        name="failing_tool",
        description="Fails honestly",
        args_model=EmptyToolArgs,
        respect_workstation_lock=False,
        handler=lambda _: ToolResult.fail("failing_tool", "I couldn't complete that, sir.", "boom"),
    ))

    async def _invoke_fail(messages, registry, cancel_token):
        res = await registry.execute("failing_tool", {})
        return res.spoken_summary, [res]

    prov = _FakeProvider()
    prov.side_effect = _invoke_fail
    daemon = _make_daemon(provider=prov, registry=reg)
    daemon.running = True
    daemon.pipeline = MagicMock()
    daemon.pipeline.mode = AudioMode.PROCESSING

    # Even if TTS throws, _speak_with_pipeline_protection logs SPEECH_PLAYBACK_FAILED & restores LISTENING
    with patch("adam_daemon.UnifiedVoiceManager.speak", side_effect=RuntimeError("speaker disconnected")):
        out = daemon._execute_command_text("Run failing tool", is_typed=False)

    assert "couldn't" in out.lower()
    evts = [r["event"] for r in daemon.diagnostics.get_records()]
    assert "SPEECH_PLAYBACK_FAILED" in evts
    assert daemon.pipeline.set_mode.call_args_list[-1][0][0] == AudioMode.LISTENING


def test_cancellation_restores_listening_and_sleep_returns_standby():
    prov = _FakeProvider()
    prov.side_effect = asyncio.CancelledError("user cancelled")
    daemon = _make_daemon(provider=prov)
    daemon.running = True
    daemon.pipeline = MagicMock()
    daemon.pipeline.mode = AudioMode.PROCESSING

    with patch("adam_daemon.UnifiedVoiceManager.speak") as mock_speak:
        out = daemon._execute_command_text("Cancel me", is_typed=False)
    assert out == ""
    mock_speak.assert_not_called()
    assert daemon.pipeline.set_mode.call_args_list[-1][0][0] == AudioMode.LISTENING

    # Sleep command returns to STANDBY and emits RETURN_TO_STANDBY
    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        sleep_msg = daemon._execute_command_text("go to sleep", is_typed=False)
    assert "sleep" in sleep_msg.lower()
    assert daemon.pipeline.set_mode.call_args_list[-1][0][0] == AudioMode.STANDBY
    assert any(r["event"] == "RETURN_TO_STANDBY" for r in daemon.diagnostics.get_records())


def test_cli_audio_health_status_display_and_backward_compat(capsys):
    base = {
        "running": True,
        "mode": "standby",
        "wake_trigger": "spoken_name",
        "muted": False,
        "workstation_locked": False,
        "active_voice": "Guy Neural",
        "history_turns": 0,
        "connectors": {},
    }
    adam_ctl.print_status(base)
    assert "AUDIO HEALTH:" not in capsys.readouterr().out

    with_audio = dict(base)
    with_audio["audio_health"] = {
        "device_name": "Realtek Audio",
        "stream_active": True,
        "worker_alive": True,
        "frame_count": 50000,
        "last_frame_age_s": 0.03,
        "callback_error_count": 0,
        "stream_reopen_count": 1,
        "muted": False,
        "vosk_loaded": True,
    }
    adam_ctl.print_status(with_audio)
    out = capsys.readouterr().out
    assert "AUDIO HEALTH:" in out
    assert "Microphone Device:    Realtek Audio" in out
    assert "Stream Active:        True" in out
    assert "Worker Alive:         True" in out
    assert "Frames Captured:      50000" in out
    assert "Last Frame Age:       0.03 seconds" in out
    assert "Stream Recoveries:    1" in out
