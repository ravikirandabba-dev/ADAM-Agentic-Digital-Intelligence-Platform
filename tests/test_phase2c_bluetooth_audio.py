"""
Phase 2C Tests: Bluetooth Earbuds & Dynamic Audio Device Support.
All Windows CoreAudio (pycaw), PortAudio (sounddevice), pygame.mixer, and TTS
interactions are mocked so no physical Bluetooth device or hardware is required.
"""

import io
import sys
import threading
import types
from unittest.mock import MagicMock, patch

import pytest

from adam.audio import (
    UnifiedAudioPipeline,
    classify_audio_device_type,
    get_default_input_endpoint,
    get_default_output_endpoint,
)
from adam.diagnostics import DiagnosticTracker
from adam.voice import EdgeTTSVoiceEngine, UnifiedVoiceManager, WindowsSAPIVoiceEngine
import adam_ctl


@pytest.fixture(autouse=True)
def _clean_diagnostics():
    tracker = DiagnosticTracker.get_instance()
    tracker.clear()
    yield
    tracker.clear()


@pytest.fixture(autouse=True)
def _reset_voice_mixer_state():
    EdgeTTSVoiceEngine._pygame_initialized = False
    EdgeTTSVoiceEngine._mixer_output_device_id = None
    EdgeTTSVoiceEngine._mixer_output_device_name = "Default System Output"
    prev_provider = UnifiedVoiceManager._active_provider
    prev_fallback = UnifiedVoiceManager._fallback_active
    yield
    EdgeTTSVoiceEngine._pygame_initialized = False
    EdgeTTSVoiceEngine._mixer_output_device_id = None
    EdgeTTSVoiceEngine._mixer_output_device_name = "Default System Output"
    UnifiedVoiceManager._active_provider = prev_provider
    UnifiedVoiceManager._fallback_active = prev_fallback


def _make_pipeline() -> UnifiedAudioPipeline:
    with patch("adam.audio.WakeWordDetector") as mock_wake:
        wake_instance = MagicMock()
        wake_instance.model = object()
        wake_instance.last_heard_text = ""
        wake_instance.last_rejection_reason = "Listening for 'Adam'"
        wake_instance.last_event_label = "STANDBY"
        wake_instance.last_rms = 0.0
        wake_instance.last_peak = 0.0
        mock_wake.return_value = wake_instance
        pipeline = UnifiedAudioPipeline()
    pipeline._running = True
    pipeline._recovery_base_backoff_seconds = 0.01
    return pipeline


def _make_fake_stream(active: bool = True):
    s = MagicMock()
    s.active = active
    s.stopped = not active
    return s


# ---------------------------------------------------------------------------
# Device type classification (conservative — never guess)
# ---------------------------------------------------------------------------

def test_classify_audio_device_type_bluetooth_markers():
    assert classify_audio_device_type("Headset (Galaxy Buds2 Pro Hands-Free)") == "bluetooth"
    assert classify_audio_device_type("AirPods Pro Stereo") == "bluetooth"
    assert classify_audio_device_type("Headphones (Sony WH-1000XM5)", "{0.0.0}.BTHENUM_123") == "bluetooth"
    assert classify_audio_device_type("Wireless Earbuds", "") == "bluetooth"
    assert classify_audio_device_type("Generic Device", "SWD\\MMDEVAPI\\BTHHFENUM_XYZ") == "bluetooth"


def test_classify_audio_device_type_built_in_markers():
    assert classify_audio_device_type("Microphone (Realtek(R) Audio)") == "built_in"
    assert classify_audio_device_type("Speakers (Realtek(R) Audio)") == "built_in"
    assert classify_audio_device_type("Microphone Array (Intel Smart Sound Technology)") == "built_in"
    assert classify_audio_device_type("Internal Digital Microphone") == "built_in"


def test_classify_audio_device_type_unknown_never_guesses():
    assert classify_audio_device_type("USB Audio Device") == "unknown"
    assert classify_audio_device_type("Line In") == "unknown"
    assert classify_audio_device_type("", "") == "unknown"


# ---------------------------------------------------------------------------
# CoreAudio endpoint helpers
# ---------------------------------------------------------------------------

def test_get_default_input_endpoint_wraps_immdevice_and_handles_missing():
    raw_imm = MagicMock(spec=["GetId"])
    raw_imm.GetId.return_value = "{0.0.1.00000000}.{bt-mic-1}"
    wrapped = MagicMock()
    wrapped.FriendlyName = "Headset (Buds Hands-Free AG Audio)"
    wrapped.id = "{0.0.1.00000000}.{bt-mic-1}"

    fake_audio_utils = MagicMock()
    fake_audio_utils.GetMicrophone.return_value = raw_imm
    fake_audio_utils.CreateDevice.return_value = wrapped
    fake_pycaw_mod = types.SimpleNamespace(AudioUtilities=fake_audio_utils)

    with patch.dict(sys.modules, {"pycaw.pycaw": fake_pycaw_mod}):
        ep = get_default_input_endpoint()
        assert ep["available"] is True
        assert ep["id"] == "{0.0.1.00000000}.{bt-mic-1}"
        assert ep["name"] == "Headset (Buds Hands-Free AG Audio)"
        assert ep["type"] == "bluetooth"

        fake_audio_utils.GetMicrophone.return_value = None
        missing = get_default_input_endpoint()
        assert missing == {"available": False, "id": None, "name": None, "type": "unknown"}

        fake_audio_utils.GetMicrophone.side_effect = RuntimeError("COM failure")
        failed = get_default_input_endpoint()
        assert failed == {"available": False, "id": None, "name": None, "type": "unknown"}


def test_get_default_output_endpoint_reads_friendly_name():
    spk = MagicMock(spec=["id", "FriendlyName"])
    spk.id = "{0.0.0.00000000}.{realtek-spk}"
    spk.FriendlyName = "Speakers (Realtek(R) Audio)"

    fake_audio_utils = MagicMock()
    fake_audio_utils.GetSpeakers.return_value = spk
    fake_pycaw_mod = types.SimpleNamespace(AudioUtilities=fake_audio_utils)

    with patch.dict(sys.modules, {"pycaw.pycaw": fake_pycaw_mod}):
        ep = get_default_output_endpoint()
        assert ep["available"] is True
        assert ep["id"] == "{0.0.0.00000000}.{realtek-spk}"
        assert ep["name"] == "Speakers (Realtek(R) Audio)"
        assert ep["type"] == "built_in"


# ---------------------------------------------------------------------------
# Dynamic microphone selection, switching, reconnect & health telemetry
# ---------------------------------------------------------------------------

def test_unchanged_healthy_stream_is_never_restarted():
    p = _make_pipeline()
    p._stream = _make_fake_stream(active=True)
    p._input_device_id = "mic-realtek"
    p._device_name = "Microphone (Realtek(R) Audio)"
    p._input_device_type = "built_in"
    p._output_device_id = "spk-realtek"
    p._output_device_name = "Speakers (Realtek(R) Audio)"
    p._output_device_type = "built_in"

    with patch(
        "adam.audio.get_default_input_endpoint",
        return_value={"available": True, "id": "mic-realtek", "name": "Microphone (Realtek(R) Audio)", "type": "built_in"},
    ), patch(
        "adam.audio.get_default_output_endpoint",
        return_value={"available": True, "id": "spk-realtek", "name": "Speakers (Realtek(R) Audio)", "type": "built_in"},
    ):
        assert p._poll_audio_devices() is None
        assert p._poll_audio_devices() is None
        assert p._stream_reopen_count == 0
        assert p._device_reconnection_count == 0


def test_bluetooth_handsfree_switch_refreshes_portaudio_without_reloading_vosk():
    p = _make_pipeline()
    original_wake_model = p.wake_detector.model
    old_stream = _make_fake_stream(active=True)
    new_stream = _make_fake_stream(active=True)
    p._stream = old_stream
    p._input_device_id = "mic-realtek"
    p._device_name = "Microphone (Realtek(R) Audio)"
    p._input_device_type = "built_in"
    p._output_device_id = "spk-realtek"
    p._output_device_name = "Speakers (Realtek(R) Audio)"
    p._output_device_type = "built_in"

    call_order = []

    def fake_close():
        call_order.append("close")
        p._stream = None

    def fake_refresh():
        # Must only refresh PortAudio while zero streams are open
        assert p._stream is None
        call_order.append("refresh")

    def fake_input_stream(**kwargs):
        call_order.append("open")
        def _start():
            # Simulate frames immediately flowing from the new Bluetooth mic
            p._frame_count += 3
        new_stream.start.side_effect = _start
        return new_stream

    bt_in = {
        "available": True,
        "id": "mic-bt-buds",
        "name": "Headset (Galaxy Buds Hands-Free AG Audio)",
        "type": "bluetooth",
    }
    bt_out = {
        "available": True,
        "id": "spk-bt-buds",
        "name": "Headphones (Galaxy Buds Stereo)",
        "type": "bluetooth",
    }

    with patch("adam.audio.get_default_input_endpoint", return_value=bt_in), \
         patch("adam.audio.get_default_output_endpoint", return_value=bt_out), \
         patch("adam.audio.sd.query_devices", return_value={"name": bt_in["name"], "index": 4}), \
         patch("adam.audio.sd.InputStream", side_effect=fake_input_stream), \
         patch.object(p, "_safe_close_stream", side_effect=fake_close), \
         patch.object(p, "_refresh_portaudio_devices", side_effect=fake_refresh):

        reason = p._poll_audio_devices()
        assert reason == "default_input_changed"
        assert p._recover_stream(reason) is True

    assert call_order == ["close", "refresh", "open"]
    assert p._device_name == "Headset (Galaxy Buds Hands-Free AG Audio)"
    assert p._input_device_id == "mic-bt-buds"
    assert p._input_device_type == "bluetooth"
    assert p._output_device_name == "Headphones (Galaxy Buds Stereo)"
    assert p._output_device_type == "bluetooth"
    assert p._device_reconnection_count == 1
    assert p._stream_reopen_count == 1
    assert p.wake_detector.model is original_wake_model

    events = [r["event"] for r in DiagnosticTracker.get_instance().get_records()]
    assert "BT_AUDIO_CONNECTED" in events
    assert "DEFAULT_MIC_CHANGED" in events
    assert "DEFAULT_SPEAKER_CHANGED" in events
    assert "AUDIO_DEVICE_RECOVERED" in events


def test_bluetooth_disconnect_and_unavailable_mic_recover_to_builtin():
    p = _make_pipeline()
    p._stream = _make_fake_stream(active=True)
    p._input_device_id = "mic-bt-buds"
    p._device_name = "Headset (AirPods Hands-Free)"
    p._input_device_type = "bluetooth"
    p._output_device_id = "spk-bt-buds"
    p._output_device_name = "Headphones (AirPods Stereo)"
    p._output_device_type = "bluetooth"

    unavail = {"available": False, "id": None, "name": None, "type": "unknown"}
    builtin_in = {"available": True, "id": "mic-realtek", "name": "Microphone (Realtek(R) Audio)", "type": "built_in"}
    builtin_out = {"available": True, "id": "spk-realtek", "name": "Speakers (Realtek(R) Audio)", "type": "built_in"}

    # Step 1: Bluetooth drops out leaving no default endpoints briefly
    with patch("adam.audio.get_default_input_endpoint", return_value=unavail), \
         patch("adam.audio.get_default_output_endpoint", return_value=unavail):
        assert p._poll_audio_devices() is None
        # Repeated unavailable polls must not spam duplicate events
        count_after_first = len(DiagnosticTracker.get_instance().get_records())
        assert p._poll_audio_devices() is None
        assert len(DiagnosticTracker.get_instance().get_records()) == count_after_first

    events = [r["event"] for r in DiagnosticTracker.get_instance().get_records()]
    assert "BT_AUDIO_DISCONNECTED" in events
    assert "MIC_DEVICE_UNAVAILABLE" in events
    assert "OUTPUT_DEVICE_UNAVAILABLE" in events

    # Step 2: Built-in laptop mic/speakers return as default
    new_stream = _make_fake_stream(active=True)
    new_stream.start.side_effect = lambda: setattr(p, "_frame_count", p._frame_count + 2)

    with patch("adam.audio.get_default_input_endpoint", return_value=builtin_in), \
         patch("adam.audio.get_default_output_endpoint", return_value=builtin_out), \
         patch("adam.audio.sd.query_devices", return_value={"name": builtin_in["name"], "index": 1}), \
         patch("adam.audio.sd.InputStream", return_value=new_stream):
        reason = p._poll_audio_devices()
        assert reason == "device_reconnected"
        assert p._recover_stream(reason) is True

    assert p._input_device_type == "built_in"
    assert p._output_device_type == "built_in"
    assert p._device_reconnection_count == 1
    assert p._input_endpoint_unavailable is False
    assert p._output_endpoint_unavailable is False


def test_refresh_portaudio_calls_terminate_and_initialize_safely():
    p = _make_pipeline()
    with patch("adam.audio.sd._terminate") as mock_term, \
         patch("adam.audio.sd._initialize") as mock_init:
        p._refresh_portaudio_devices()
        mock_term.assert_called_once()
        mock_init.assert_called_once()

    # Errors in terminate/initialize must never crash recovery
    with patch("adam.audio.sd._terminate", side_effect=RuntimeError("boom")):
        p._refresh_portaudio_devices()


def test_no_duplicate_streams_or_workers_on_concurrent_recovery():
    p = _make_pipeline()
    p._stream = _make_fake_stream(active=True)
    p._recovery_lock.acquire()
    try:
        assert p._recover_stream("default_input_changed") is False
    finally:
        p._recovery_lock.release()

    # Ensure start() is a no-op when already running (no duplicate stream/worker)
    with patch.object(p, "_open_and_start_stream") as mock_open, \
         patch.object(p, "_start_worker_thread") as mock_worker:
        p.start()
        mock_open.assert_not_called()
        mock_worker.assert_not_called()


def test_get_live_audio_stats_includes_phase2c_and_phase2b_fields():
    p = _make_pipeline()
    p._device_name = "Headset (Buds Hands-Free)"
    p._input_device_id = "mic-1"
    p._input_device_type = "bluetooth"
    p._output_device_id = "spk-1"
    p._output_device_name = "Headphones (Buds Stereo)"
    p._output_device_type = "bluetooth"
    p._device_reconnection_count = 3
    p._last_device_change_event = "Audio device recovered: 'Headset (Buds Hands-Free)' [bluetooth]"
    p._stream = _make_fake_stream(active=True)

    stats = p.get_live_audio_stats()
    # Phase 2B preserved
    assert stats["stream_active"] is True
    assert "worker_alive" in stats
    assert "frame_count" in stats
    assert "stream_reopen_count" in stats
    # Phase 2C added
    assert stats["input_device_id"] == "mic-1"
    assert stats["input_device_type"] == "bluetooth"
    assert stats["output_device_id"] == "spk-1"
    assert stats["output_device_name"] == "Headphones (Buds Stereo)"
    assert stats["output_device_type"] == "bluetooth"
    assert stats["device_reconnection_count"] == 3
    assert "Buds Hands-Free" in stats["last_device_change_event"]


# ---------------------------------------------------------------------------
# Dynamic output device switching (EdgeTTS + ElevenLabs playback)
# ---------------------------------------------------------------------------

def test_edge_tts_mixer_reinitializes_only_when_output_device_changes():
    fake_mixer = MagicMock()
    fake_mixer.get_init.return_value = True
    fake_pygame = types.SimpleNamespace(mixer=fake_mixer)

    with patch.dict(sys.modules, {"pygame": fake_pygame}):
        # Initial open on built-in speakers
        with patch.object(
            EdgeTTSVoiceEngine,
            "_get_current_output_endpoint",
            return_value=("spk-realtek", "Speakers (Realtek(R) Audio)"),
        ):
            EdgeTTSVoiceEngine._ensure_mixer()
            assert fake_mixer.init.call_count == 1
            assert fake_mixer.quit.call_count == 0
            # Unchanged device -> must NOT restart mixer
            EdgeTTSVoiceEngine._ensure_mixer()
            assert fake_mixer.init.call_count == 1
            assert fake_mixer.quit.call_count == 0

        # Switch to Bluetooth earbuds -> quit + re-init cleanly
        with patch.object(
            EdgeTTSVoiceEngine,
            "_get_current_output_endpoint",
            return_value=("spk-bt-buds", "Headphones (Galaxy Buds Stereo)"),
        ):
            EdgeTTSVoiceEngine._ensure_mixer()
            assert fake_mixer.quit.call_count == 1
            assert fake_mixer.init.call_count == 2
            assert EdgeTTSVoiceEngine._mixer_output_device_id == "spk-bt-buds"

    events = [r["event"] for r in DiagnosticTracker.get_instance().get_records()]
    assert "PLAYBACK_DEVICE_SWITCHED" in events


def test_edge_tts_mid_speech_disconnect_resets_mixer_and_falls_back_to_sapi():
    fake_mixer = MagicMock()
    fake_mixer.get_init.return_value = True
    fake_mixer.music.play.side_effect = RuntimeError("Audio device lost")
    fake_pygame = types.SimpleNamespace(mixer=fake_mixer)

    async def _fake_synth(text, voice_name):
        return b"FAKE_MP3_BYTES"

    with patch.dict(sys.modules, {"pygame": fake_pygame}), \
         patch.object(EdgeTTSVoiceEngine, "_get_current_output_endpoint", return_value=("spk-bt", "Buds")), \
         patch.object(EdgeTTSVoiceEngine, "synthesize_audio", side_effect=_fake_synth), \
         patch.object(WindowsSAPIVoiceEngine, "speak") as mock_sapi:
        EdgeTTSVoiceEngine._ensure_mixer()
        assert EdgeTTSVoiceEngine._pygame_initialized is True

        EdgeTTSVoiceEngine.speak("Hello, sir.", voice_name="en-US-GuyNeural", async_mode=False)

        assert EdgeTTSVoiceEngine._pygame_initialized is False
        assert EdgeTTSVoiceEngine._mixer_output_device_id is None
        mock_sapi.assert_called_once()

    events = [r["event"] for r in DiagnosticTracker.get_instance().get_records()]
    assert "PLAYBACK_ERROR" in events


def test_elevenlabs_mid_speech_disconnect_resets_mixer_without_setting_402_fallback():
    fake_mixer = MagicMock()
    fake_mixer.get_init.return_value = True
    fake_mixer.music.play.side_effect = RuntimeError("Bluetooth device disconnected")
    fake_pygame = types.SimpleNamespace(mixer=fake_mixer)

    async def _fake_stream(text, turn_id, cancel_token=None):
        yield b"FAKE_AUDIO"

    UnifiedVoiceManager._active_provider = "elevenlabs"
    UnifiedVoiceManager._fallback_active = False

    with patch.dict(sys.modules, {"pygame": fake_pygame}), \
         patch("adam.voice.Settings.get_elevenlabs_api_key", return_value="fake-key"), \
         patch("adam.voice.ElevenLabsVoiceEngine.stream_speech", side_effect=_fake_stream), \
         patch.object(EdgeTTSVoiceEngine, "_get_current_output_endpoint", return_value=("spk-bt", "Buds")), \
         patch.object(EdgeTTSVoiceEngine, "speak") as mock_edge:
        EdgeTTSVoiceEngine._ensure_mixer()
        UnifiedVoiceManager.speak("Testing output switch, sir.", async_mode=False)

        assert EdgeTTSVoiceEngine._pygame_initialized is False
        assert UnifiedVoiceManager._fallback_active is False
        mock_edge.assert_called_once()


# ---------------------------------------------------------------------------
# CLI status output
# ---------------------------------------------------------------------------

def test_adam_ctl_print_status_displays_phase2c_audio_device_info(capsys):
    data = {
        "running": True,
        "mode": "standby",
        "wake_trigger": "spoken_name",
        "muted": False,
        "workstation_locked": False,
        "active_voice": "Edge Neural",
        "history_turns": 2,
        "audio_health": {
            "device_name": "Headset (Galaxy Buds Hands-Free)",
            "input_device_type": "bluetooth",
            "output_device_name": "Headphones (Galaxy Buds Stereo)",
            "output_device_type": "bluetooth",
            "stream_active": True,
            "worker_alive": True,
            "frame_count": 1234,
            "last_frame_age_s": 0.03,
            "callback_error_count": 0,
            "stream_reopen_count": 1,
            "device_reconnection_count": 1,
            "last_device_change_event": "Default speaker changed to 'Headphones (Galaxy Buds Stereo)' [bluetooth]",
            "muted": False,
            "vosk_loaded": True,
        },
        "connectors": {},
    }
    adam_ctl.print_status(data)
    out = capsys.readouterr().out
    assert "Headset (Galaxy Buds Hands-Free) [bluetooth]" in out
    assert "Headphones (Galaxy Buds Stereo) [bluetooth]" in out
    assert "Device Reconnections: 1" in out
    assert "Default speaker changed to 'Headphones (Galaxy Buds Stereo)' [bluetooth]" in out
