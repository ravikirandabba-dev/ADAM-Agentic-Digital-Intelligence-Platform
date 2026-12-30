"""
Unified Background Audio Pipeline for ADAM.
Single continuous microphone capture pipeline handling:
1. Local two-clap wake detection in STANDBY mode (150–700ms window with echo rejection).
2. Ready tone playback aligned with actual playback completion.
3. Rolling pre-roll buffer preserving unvoiced consonants and initial words.
4. Voice Activity Detection (VAD) and silence endpointing.
5. In-speech interruption detection ("Adam, stop") while ignoring assistant voice echo.
6. Speech-to-Text transcription with zero browser dependency.
7. Microphone mute toggle and clean hardware release on exit.
"""

import time
import queue
import threading
import winsound
import re
import json
from enum import Enum
from collections import deque
from typing import Optional, Callable, Tuple, Dict, Any
import numpy as np
import sounddevice as sd
import speech_recognition as sr
import vosk

# Suppress verbose C++ Kaldi logs from Vosk
vosk.SetLogLevel(-1)

from adam.config import Settings, get_default_vosk_model_path
from adam.diagnostics import DiagnosticTracker

SAMPLE_RATE = 16000
BLOCK_SIZE = 512  # 32ms frames (512 / 16000 = 0.032s)

_BLUETOOTH_INDICATORS = (
    "bluetooth",
    "bthhf",
    "bthenum",
    "bthhfenum",
    "hands-free",
    "hands free",
    "airpods",
    "earbuds",
    "buds",
    "headset",
    "a2dp",
    "tws",
    "wireless",
)
_BUILT_IN_INDICATORS = (
    "realtek",
    "intel smart sound",
    "internal",
    "built-in",
    "built in",
    "digital microphone",
    "microphone array",
    "high definition audio",
)


def classify_audio_device_type(name: str, device_id: str = "") -> str:
    """
    Conservatively classifies an audio endpoint as 'bluetooth', 'built_in', or 'unknown'.
    Never guesses when Windows does not expose a strong indicator.
    """
    haystack = f"{name or ''} {device_id or ''}".lower()
    if not haystack.strip():
        return "unknown"
    if any(marker in haystack for marker in _BLUETOOTH_INDICATORS):
        return "bluetooth"
    if any(marker in haystack for marker in _BUILT_IN_INDICATORS):
        return "built_in"
    return "unknown"


def _resolve_immdevice_info(raw_dev: Any, fallback_name: str) -> Dict[str, Any]:
    """Extracts endpoint ID, friendly name, and conservative type from a pycaw device."""
    if raw_dev is None:
        return {"available": False, "id": None, "name": None, "type": "unknown"}

    dev_id: Optional[str] = None
    name: Optional[str] = None

    try:
        if hasattr(raw_dev, "GetId"):
            raw_id = raw_dev.GetId()
            if raw_id:
                dev_id = str(raw_id)
        elif hasattr(raw_dev, "id") and raw_dev.id:
            dev_id = str(raw_dev.id)
    except Exception:
        dev_id = None

    try:
        if hasattr(raw_dev, "FriendlyName") and raw_dev.FriendlyName:
            name = str(raw_dev.FriendlyName)
    except Exception:
        name = None

    if not name:
        try:
            from pycaw.pycaw import AudioUtilities
            wrapped = AudioUtilities.CreateDevice(raw_dev)
            friendly = getattr(wrapped, "FriendlyName", None)
            if friendly:
                name = str(friendly)
            if not dev_id and getattr(wrapped, "id", None):
                dev_id = str(wrapped.id)
        except Exception:
            pass

    resolved_name = name or fallback_name
    return {
        "available": True,
        "id": dev_id,
        "name": resolved_name,
        "type": classify_audio_device_type(resolved_name, dev_id or ""),
    }


def get_default_input_endpoint() -> Dict[str, Any]:
    """Safely queries Windows CoreAudio for the current default input (microphone) endpoint."""
    try:
        from pycaw.pycaw import AudioUtilities
        raw_dev = AudioUtilities.GetMicrophone()
        return _resolve_immdevice_info(raw_dev, "Default System Microphone")
    except Exception:
        return {"available": False, "id": None, "name": None, "type": "unknown"}


def get_default_output_endpoint() -> Dict[str, Any]:
    """Safely queries Windows CoreAudio for the current default output (speaker/earbuds) endpoint."""
    try:
        from pycaw.pycaw import AudioUtilities
        raw_dev = AudioUtilities.GetSpeakers()
        return _resolve_immdevice_info(raw_dev, "Default System Output")
    except Exception:
        return {"available": False, "id": None, "name": None, "type": "unknown"}


class AudioMode(str, Enum):
    STANDBY = "standby"          # Listening only for 2 claps
    LISTENING = "listening"      # Capturing user speech
    PROCESSING = "processing"    # Transcribing / thinking
    SPEAKING = "speaking"        # Output playback active (monitoring for "stop" interruption)
    MUTED = "muted"              # Microphone muted


class TwoClapDetector:
    """
    Detects two distinct physical claps within a configurable interval (150–850 ms).
    - Uses monotonic clock for rock-solid timing.
    - Rejects room reverberation / clap echo (< 150 ms).
    - Silently expires if only one clap occurs (> 850 ms) with zero chime.
    - Emits wake signal only on valid second clap.
    """
    def __init__(
        self,
        min_interval: Optional[float] = None,
        max_interval: Optional[float] = None,
        peak_threshold: Optional[float] = None,
        crest_factor: float = 3.0
    ):
        Settings.reload()
        self.min_interval = min_interval if min_interval is not None else Settings.CLAP_MIN_INTERVAL
        self.max_interval = max_interval if max_interval is not None else Settings.CLAP_MAX_INTERVAL
        self.peak_threshold = peak_threshold if peak_threshold is not None else Settings.CLAP_PEAK_THRESHOLD
        self.crest_factor = crest_factor

        self.background_rms = 50.0
        self.first_clap_time: Optional[float] = None  # Monotonic timestamp of clap 1
        self.last_trigger_time: float = 0.0           # Monotonic timestamp of wake
        self.cooldown_seconds: float = 1.0            # Cooldown after confirmed wake

        # Diagnostic state tracking
        self.last_peak = 0.0
        self.last_rms = 0.0
        self.last_interval_ms = 0.0
        self.last_rejection_reason = "No transients detected"
        self.last_event_label = "STANDBY"

    def reset(self):
        """Resets detector state to silent standby."""
        self.first_clap_time = None
        self.last_event_label = "STANDBY"

    def process_frame(self, frame_int16: np.ndarray) -> bool:
        """
        Processes a single 32ms audio frame.
        Returns True ONLY when a valid second clap confirms wake-up.
        """
        now = time.monotonic()

        # Cooldown guard after a wake event
        if now - self.last_trigger_time < self.cooldown_seconds:
            return False

        # Check for silent timeout of first clap
        if self.first_clap_time is not None:
            if (now - self.first_clap_time) > self.max_interval:
                elapsed_ms = (now - self.first_clap_time) * 1000
                self.last_rejection_reason = f"Timeout ({elapsed_ms:.0f}ms > {self.max_interval*1000:.0f}ms)"
                self.last_event_label = "CLAP_TIMEOUT"
                DiagnosticTracker.get_instance().record_event(
                    "CLAP_TIMEOUT",
                    f"First clap expired silently after {elapsed_ms:.0f}ms (> {self.max_interval*1000:.0f}ms). Standby maintained."
                )
                self.first_clap_time = None

        samples = frame_int16.astype(np.float32)
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples ** 2)))
        self.last_peak = peak
        self.last_rms = rms

        # Dynamic background noise floor tracking during quiet frames
        if peak < self.peak_threshold * 0.4:
            self.background_rms = 0.95 * self.background_rms + 0.05 * max(rms, 10.0)

        # Transient spike detection
        is_transient = False
        ratio_to_bg = peak / (self.background_rms + 1.0)
        ratio_to_rms = peak / (rms + 1.0)

        if peak > self.peak_threshold:
            if ratio_to_bg > 4.5 and ratio_to_rms > self.crest_factor:
                is_transient = True
            else:
                self.last_rejection_reason = f"Below spike ratio (bg_ratio={ratio_to_bg:.1f}, crest={ratio_to_rms:.1f})"

        if not is_transient:
            return False

        # Acoustic transient identified
        if self.first_clap_time is None:
            # Clap 1: start the timer window
            self.first_clap_time = now
            self.last_rejection_reason = f"Clap 1 detected (peak={peak:.0f}). Awaiting 2nd clap."
            self.last_event_label = "CLAP_1"
            DiagnosticTracker.get_instance().record_event(
                "CLAP_1",
                f"First clap detected (peak={peak:.0f}, rms={rms:.0f}). Awaiting 2nd clap [{self.min_interval*1000:.0f}-{self.max_interval*1000:.0f}ms]..."
            )
            return False
        else:
            dt = now - self.first_clap_time
            self.last_interval_ms = dt * 1000

            # Check for echo / reverberation from Clap 1
            if dt < self.min_interval:
                self.last_rejection_reason = f"Echo rejected ({dt*1000:.1f}ms < {self.min_interval*1000:.0f}ms)"
                self.last_event_label = "ECHO_REJECTED"
                DiagnosticTracker.get_instance().record_event(
                    "ECHO_REJECTED",
                    f"Secondary transient at {dt*1000:.1f}ms (< {self.min_interval*1000:.0f}ms) rejected as clap reverberation."
                )
                # Keep first_clap_time active; do not reset
                return False

            # Check if within valid two-clap window
            elif dt <= self.max_interval:
                self.last_rejection_reason = f"Confirmed 2nd clap (interval={dt*1000:.1f}ms)"
                self.last_event_label = "CLAP_2_CONFIRMED"
                DiagnosticTracker.get_instance().record_event(
                    "CLAP_2",
                    f"Second distinct clap confirmed (delta={dt*1000:.1f}ms). WAKE TRIGGERED."
                )
                self.first_clap_time = None
                self.last_trigger_time = now
                return True

            # If dt > max_interval (edge case if frame loop delayed)
            else:
                self.first_clap_time = now
                self.last_rejection_reason = f"Previous expired. New first clap detected (peak={peak:.0f})"
                self.last_event_label = "CLAP_1"
                DiagnosticTracker.get_instance().record_event(
                    "CLAP_1",
                    f"Previous clap expired. New first clap detected (peak={peak:.0f})."
                )
                return False


# Backwards compatibility alias
ClapDetector = TwoClapDetector


class WakeWordDetector:
    """
    Local Wake Word Detector for ADAM using offline Vosk small model.
    Monitors 16kHz audio stream in STANDBY mode with zero cloud upload.
    Distinguishes:
    1. Wake-word only ('adam', 'hey adam') -> ('WAKE_ONLY', '', raw_pcm)
    2. Wake-word + command ('adam open notepad') -> ('WAKE_COMMAND', 'open notepad', raw_pcm)
    3. Non-wake speech ('i spoke to adam') -> silently ignored, returns None.
    """
    def __init__(
        self,
        model_path: Optional[str] = None,
        speech_energy_threshold: float = 220.0,
        silence_endpoint_delay: float = 0.50
    ):
        Settings.reload()
        explicit_path = str(model_path).strip() if model_path is not None else ""
        configured_path = str(Settings.VOSK_MODEL_PATH).strip() if Settings.VOSK_MODEL_PATH is not None else ""
        self.model_path = explicit_path or configured_path or get_default_vosk_model_path()
        self.speech_energy_threshold = speech_energy_threshold
        self.silence_endpoint_delay = silence_endpoint_delay
        self.wake_pattern = re.compile(r"^(?:(?:hey|hi|hello|ok|okay)\s+)?adam\b[,\s]*", re.IGNORECASE)

        try:
            self.model = vosk.Model(self.model_path)
        except Exception as e:
            print(f"[Audio] Warning: Could not load Vosk model from {self.model_path}: {e}")
            self.model = None

        self._preroll_buffer: deque = deque(maxlen=10)  # 10 * 32ms = 320ms pre-roll
        self.recognizer: Optional[vosk.KaldiRecognizer] = None
        self.speech_started = False
        self.speech_start_time = 0.0
        self.last_voice_time = 0.0
        self.current_frames = []

        # Diagnostic state tracking
        self.last_heard_text = ""
        self.last_event_label = "STANDBY"
        self.last_rejection_reason = "Listening for 'Adam'"
        self.last_peak = 0.0
        self.last_rms = 0.0

    def reset(self):
        """Resets detector state to silent standby."""
        self.speech_started = False
        self.speech_start_time = 0.0
        self.last_voice_time = 0.0
        self.current_frames.clear()
        self._preroll_buffer.clear()
        self.recognizer = None
        self.last_event_label = "STANDBY"
        self.last_rejection_reason = "Listening for 'Adam'"

    def _init_recognizer(self):
        if self.model is not None:
            self.recognizer = vosk.KaldiRecognizer(self.model, SAMPLE_RATE)

    def process_frame(
        self,
        frame_int16: np.ndarray,
        timestamp: Optional[float] = None
    ) -> Optional[Tuple[str, str, bytes]]:
        """
        Processes a single 32ms audio frame (512 samples at 16kHz).
        Returns:
            ("WAKE_ONLY", "", raw_pcm) if user said 'Adam' alone
            ("WAKE_COMMAND", command_str, raw_pcm) if user said 'Adam, <command>' in one breath
            None if silence, active speech in progress, or rejected utterance.
        """
        if self.model is None:
            return None

        now = timestamp if timestamp is not None else time.monotonic()
        samples = frame_int16.astype(np.float32)
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples ** 2)))
        self.last_peak = peak
        self.last_rms = rms
        raw_bytes = frame_int16.tobytes()

        # Voice activity gating
        is_voice = rms > self.speech_energy_threshold

        if not self.speech_started:
            if not is_voice:
                self._preroll_buffer.append(raw_bytes)
                return None

            # Voice onset detected!
            self.speech_started = True
            self.speech_start_time = now
            self.last_voice_time = now
            self.current_frames = list(self._preroll_buffer)
            self.current_frames.append(raw_bytes)
            self._preroll_buffer.clear()

            self._init_recognizer()
            if self.recognizer is not None:
                for b in self.current_frames:
                    self.recognizer.AcceptWaveform(b)
            return None

        # Speech is currently active or trailing silence
        self.current_frames.append(raw_bytes)
        if is_voice:
            self.last_voice_time = now

        # Ensure silence and speech frames reach the recognizer's end-of-speech logic!
        is_final_wave = False
        if self.recognizer is not None:
            is_final_wave = self.recognizer.AcceptWaveform(raw_bytes)

        silence_duration = now - self.last_voice_time
        total_duration = now - self.speech_start_time

        # Check for speech endpoint:
        # 1. Vosk internal endpoint + brief pause, OR
        # 2. Silence duration >= silence_endpoint_delay (default 0.50s), OR
        # 3. Maximum utterance safety timeout (8.0s)
        endpoint_reached = False
        if is_final_wave and silence_duration >= 0.35:
            endpoint_reached = True
        elif silence_duration >= self.silence_endpoint_delay:
            endpoint_reached = True
        elif total_duration >= 8.0:
            endpoint_reached = True

        if not endpoint_reached:
            return None

        # Endpoint reached! Finalize transcription
        recognized_text = ""
        if self.recognizer is not None:
            if is_final_wave:
                res_json = json.loads(self.recognizer.Result())
            else:
                res_json = json.loads(self.recognizer.FinalResult())
            recognized_text = res_json.get("text", "").strip()

        raw_pcm = b"".join(self.current_frames)
        self.last_heard_text = recognized_text

        # Evaluate recognized text
        result = None
        if not recognized_text:
            self.last_rejection_reason = "Unrecognized acoustic transient"
            self.last_event_label = "REJECTED_NOISE"
        else:
            match = self.wake_pattern.match(recognized_text)
            if not match:
                # Phrase does NOT start with Adam! (e.g. "i spoke to adam yesterday")
                self.last_rejection_reason = f"Ignored: '{recognized_text}' (does not start with Adam)"
                self.last_event_label = "WAKE_IGNORED"
                DiagnosticTracker.get_instance().record_event(
                    "WAKE_IGNORED",
                    f"Ignored utterance '{recognized_text}' (must start with Adam). Remaining in STANDBY."
                )
            else:
                remainder = recognized_text[match.end():].strip()
                if not remainder:
                    # User said "Adam" alone
                    self.last_rejection_reason = "Confirmed wake word 'Adam'"
                    self.last_event_label = "WAKE_ONLY_CONFIRMED"
                    DiagnosticTracker.get_instance().record_event(
                        "WAKE_ONLY",
                        "Spoken wake word 'Adam' confirmed. Acknowledging with 'Yes, sir?'."
                    )
                    result = ("WAKE_ONLY", "", raw_pcm)
                else:
                    # User said "Adam, <command>" in one breath
                    self.last_rejection_reason = f"Confirmed wake command: '{remainder}'"
                    self.last_event_label = "WAKE_COMMAND_CONFIRMED"
                    DiagnosticTracker.get_instance().record_event(
                        "WAKE_COMMAND",
                        f"Spoken wake command in one breath confirmed: '{remainder}'. Routing to dispatcher."
                    )
                    result = ("WAKE_COMMAND", remainder, raw_pcm)

        # Reset detector state back to standby
        self.speech_started = False
        self.current_frames.clear()
        self.recognizer = None
        return result


class UnifiedAudioPipeline:
    def __init__(
        self,
        on_wake_only: Optional[Callable[[], None]] = None,
        on_wake_command: Optional[Callable[[str, bytes], None]] = None,
        on_speech_captured: Optional[Callable[[bytes], None]] = None,
        on_interrupt: Optional[Callable[[], None]] = None,
        on_clap_detected: Optional[Callable[[], None]] = None
    ):
        self.on_wake_only = on_wake_only
        self.on_wake_command = on_wake_command
        self.on_speech_captured = on_speech_captured
        self.on_interrupt = on_interrupt
        self.on_clap_detected = on_clap_detected

        self.mode = AudioMode.STANDBY
        self._muted = False
        self._running = False
        self._chime_active = False
        self._ignore_until = 0.0

        self._stream: Optional[sd.InputStream] = None
        self._queue = queue.Queue(maxsize=150)
        self._thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._recovery_lock = threading.Lock()
        self._telemetry_lock = threading.Lock()

        self.stall_timeout_seconds = 5.0
        self.max_recovery_backoff_seconds = 30.0
        self._recovery_base_backoff_seconds = 1.0

        self.clap_detector = TwoClapDetector()
        self.wake_detector = WakeWordDetector()
        self.recognizer = sr.Recognizer()

        # Diagnostic telemetry & stream health
        self._frame_count = 0
        self._last_frame_monotonic = 0.0
        self._last_portaudio_status = ""
        self._pending_status_alert: Optional[str] = None
        self._callback_error_count = 0
        self._stream_finished_unexpectedly = False
        self._stream_reopen_count = 0
        self._last_recovery_time: Optional[float] = None
        self._consecutive_recovery_failures = 0
        self._device_name = "Default System Microphone"
        self._device_index = None
        self._input_device_id: Optional[str] = None
        self._input_device_type: str = "unknown"
        self._output_device_id: Optional[str] = None
        self._output_device_name: str = "Default System Output"
        self._output_device_type: str = "unknown"
        self._device_reconnection_count: int = 0
        self._last_device_change_event: Optional[str] = None
        self._last_device_poll_monotonic: float = 0.0
        self._device_poll_interval_seconds: float = 2.5
        self._input_endpoint_unavailable: bool = False
        self._output_endpoint_unavailable: bool = False

        # Speech accumulation & pre-roll state
        # 8 frames * 32ms = 256ms pre-roll rolling buffer
        self._preroll_buffer: deque = deque(maxlen=8)
        self.speech_frames = []
        self.speech_started = False
        self.last_speech_time = 0.0
        self.listen_start_time = 0.0
        self.speech_energy_threshold = 280.0  # RMS threshold for voice activity

        # Interruption capture state (during SPEAKING mode)
        self._interrupt_frames = []
        self._last_interrupt_check = 0.0

    def _refresh_portaudio_devices(self) -> None:
        """
        Safely refreshes PortAudio's cached device table so newly connected or
        disconnected Bluetooth microphones become visible. Must only be called
        when no input stream is currently open.
        """
        try:
            if hasattr(sd, "_terminate") and hasattr(sd, "_initialize"):
                sd._terminate()
                sd._initialize()
        except Exception:
            pass

    def _sync_output_endpoint_snapshot(self) -> Dict[str, Any]:
        """Reads and stores the current Windows default output endpoint without touching playback."""
        out_ep = get_default_output_endpoint()
        if out_ep.get("available"):
            self._output_device_id = out_ep.get("id")
            self._output_device_name = out_ep.get("name") or "Default System Output"
            self._output_device_type = out_ep.get("type") or "unknown"
            self._output_endpoint_unavailable = False
        return out_ep

    def _open_and_start_stream(self) -> bool:
        """Opens and starts the configured 16kHz mono int16 input stream without reloading Vosk."""
        in_ep = get_default_input_endpoint()
        try:
            in_dev = sd.query_devices(kind='input')
            sd_name = in_dev.get("name") if isinstance(in_dev, dict) else None
            self._device_name = sd_name or in_ep.get("name") or "Default System Microphone"
            self._device_index = in_dev.get("index", None) if isinstance(in_dev, dict) else None
        except Exception:
            self._device_name = in_ep.get("name") or "Default System Microphone"
            self._device_index = None

        if in_ep.get("available"):
            self._input_device_id = in_ep.get("id")
            self._input_endpoint_unavailable = False
        self._input_device_type = classify_audio_device_type(
            self._device_name,
            self._input_device_id or "",
        )
        if self._input_device_type == "unknown" and in_ep.get("type") in ("bluetooth", "built_in"):
            self._input_device_type = in_ep["type"]

        self._stream_finished_unexpectedly = False
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=self._audio_callback,
            finished_callback=self._on_stream_finished,
        )
        stream.start()
        self._stream = stream
        return True

    def _safe_close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _on_stream_finished(self) -> None:
        """Non-blocking PortAudio finished_callback; signals unexpected stream termination."""
        if self._running and not self._stop_event.is_set():
            self._stream_finished_unexpectedly = True

    def start(self):
        """Starts the single continuous microphone stream and lightweight health watchdog."""
        if self._running:
            return

        self._stop_event.clear()
        self._running = True
        self._last_frame_monotonic = time.monotonic()
        self._stream_finished_unexpectedly = False
        try:
            self._open_and_start_stream()
            self._sync_output_endpoint_snapshot()
            self._last_device_poll_monotonic = time.monotonic()
            DiagnosticTracker.get_instance().record_event(
                "MIC_STREAM_STARTED",
                f"Microphone stream started on '{self._device_name}' [{self._input_device_type}] ({SAMPLE_RATE}Hz, mono, int16).",
            )
        except Exception as e:
            print(f"[Audio] Error opening microphone input stream: {e}")
            DiagnosticTracker.get_instance().record_event(
                "MIC_STREAM_ERROR",
                f"Failed to start microphone stream on '{self._device_name}': {type(e).__name__}",
            )
            self._running = False
            return

        self._start_worker_thread()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            daemon=True,
            name="ADAM_AudioWatchdog",
        )
        self._watchdog_thread.start()
        print(f"[Audio] Unified microphone capture pipeline started on '{self._device_name}'.")

    def _start_worker_thread(self) -> None:
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="ADAM_AudioWorker")
        self._thread.start()

    def _check_stream_flags(self) -> Tuple[bool, bool]:
        stream = self._stream
        if stream is None:
            return False, True
        try:
            active = bool(getattr(stream, "active", False))
        except Exception:
            active = False
        try:
            stopped = bool(getattr(stream, "stopped", not active))
        except Exception:
            stopped = not active
        return active, stopped

    def _recover_stream(self, reason: str) -> bool:
        """
        Safely stops/closes and reopens the input stream with bounded exponential backoff.
        Single-flight via _recovery_lock; interruptible by _stop_event during shutdown.
        Never reloads the Vosk model.
        """
        if not self._recovery_lock.acquire(blocking=False):
            return False
        try:
            if not self._running or self._muted or self._stop_event.is_set():
                return False

            with self._telemetry_lock:
                attempt = self._consecutive_recovery_failures + 1
            backoff_s = min(
                self._recovery_base_backoff_seconds * (2 ** min(max(attempt - 1, 0), 8)),
                self.max_recovery_backoff_seconds,
            )

            DiagnosticTracker.get_instance().record_event(
                "MIC_STREAM_RECOVERY_STARTED",
                f"Recovering microphone stream (reason={reason}, attempt={attempt}, backoff={backoff_s:.1f}s).",
            )

            # First failure recovers promptly; subsequent consecutive failures apply bounded backoff
            if attempt > 1 and self._stop_event.wait(timeout=backoff_s):
                return False

            if not self._running or self._muted or self._stop_event.is_set():
                return False

            frames_before = self._frame_count
            prev_input_id = self._input_device_id
            prev_input_name = self._device_name
            self._safe_close_stream()

            # Refresh PortAudio device table while zero streams are open so new Bluetooth devices appear
            self._refresh_portaudio_devices()

            # Flush stale audio and reset detector state so stale frames cannot trigger false wakes
            self._flush_queue()
            self._preroll_buffer.clear()
            self.clap_detector.reset()
            self.wake_detector.reset()

            self._open_and_start_stream()

            # Verify fresh frames actually resume (bounded, interruptible wait up to 1.5s)
            verify_deadline = time.monotonic() + 1.5
            resumed = False
            while time.monotonic() < verify_deadline and not self._stop_event.is_set():
                if self._frame_count > frames_before:
                    resumed = True
                    break
                if self._stop_event.wait(timeout=0.05):
                    return False

            if not resumed:
                raise RuntimeError("Microphone reopened but delivered no new frames within 1.5s.")

            device_switched = (
                reason in ("default_input_changed", "device_reconnected")
                or (
                    prev_input_id is not None
                    and self._input_device_id is not None
                    and prev_input_id != self._input_device_id
                )
            )
            with self._telemetry_lock:
                self._stream_reopen_count += 1
                if device_switched:
                    self._device_reconnection_count += 1
                    self._last_device_change_event = (
                        f"Audio device recovered: '{self._device_name}' [{self._input_device_type}]"
                    )
                self._consecutive_recovery_failures = 0
                self._last_recovery_time = round(time.time(), 3)
            self._stream_finished_unexpectedly = False

            DiagnosticTracker.get_instance().record_event(
                "MIC_STREAM_RECOVERED",
                f"Microphone stream recovered on '{self._device_name}' [{self._input_device_type}] (reopens={self._stream_reopen_count}).",
            )
            if device_switched:
                DiagnosticTracker.get_instance().record_event(
                    "AUDIO_DEVICE_RECOVERED",
                    f"Switched microphone from '{prev_input_name}' to '{self._device_name}' [{self._input_device_type}] (reconnections={self._device_reconnection_count}).",
                )
            return True
        except Exception as e:
            with self._telemetry_lock:
                self._consecutive_recovery_failures += 1
            DiagnosticTracker.get_instance().record_event(
                "MIC_STREAM_RECOVERY_FAILED",
                f"Microphone recovery failed (consecutive={self._consecutive_recovery_failures}): {type(e).__name__}",
            )
            return False
        finally:
            self._recovery_lock.release()

    def _poll_audio_devices(self) -> Optional[str]:
        """
        Lightweight check for Windows default input/output endpoint changes and Bluetooth
        connect/disconnect transitions. Never restarts a healthy, unchanged stream.
        Returns a recovery reason string if the input stream should be switched, else None.
        """
        tracker = DiagnosticTracker.get_instance()
        recovery_reason: Optional[str] = None

        # --- Output (speaker / earbuds) endpoint ---
        out_ep = get_default_output_endpoint()
        if not out_ep.get("available"):
            if not self._output_endpoint_unavailable:
                prev_out_name = self._output_device_name
                prev_out_type = self._output_device_type
                self._output_endpoint_unavailable = True
                if prev_out_type == "bluetooth":
                    tracker.record_event(
                        "BT_AUDIO_DISCONNECTED",
                        f"Bluetooth output '{prev_out_name}' disconnected.",
                    )
                tracker.record_event(
                    "OUTPUT_DEVICE_UNAVAILABLE",
                    f"No default playback device available (was '{prev_out_name}').",
                )
                with self._telemetry_lock:
                    self._last_device_change_event = f"Output unavailable (was '{prev_out_name}')"
        else:
            new_out_id = out_ep.get("id")
            new_out_name = out_ep.get("name") or "Default System Output"
            new_out_type = out_ep.get("type") or "unknown"
            if self._output_device_id is None and not self._output_endpoint_unavailable:
                self._output_device_id = new_out_id
                self._output_device_name = new_out_name
                self._output_device_type = new_out_type
            elif self._output_endpoint_unavailable or (new_out_id != self._output_device_id):
                prev_out_name = self._output_device_name
                prev_out_type = self._output_device_type
                self._output_device_id = new_out_id
                self._output_device_name = new_out_name
                self._output_device_type = new_out_type
                self._output_endpoint_unavailable = False
                if prev_out_type == "bluetooth" and new_out_type != "bluetooth":
                    tracker.record_event(
                        "BT_AUDIO_DISCONNECTED",
                        f"Bluetooth output '{prev_out_name}' disconnected; switched to '{new_out_name}'.",
                    )
                elif new_out_type == "bluetooth" and prev_out_type != "bluetooth":
                    tracker.record_event(
                        "BT_AUDIO_CONNECTED",
                        f"Bluetooth output '{new_out_name}' connected as default speaker.",
                    )
                tracker.record_event(
                    "DEFAULT_SPEAKER_CHANGED",
                    f"Default playback device changed: '{prev_out_name}' [{prev_out_type}] -> '{new_out_name}' [{new_out_type}].",
                )
                with self._telemetry_lock:
                    self._last_device_change_event = f"Default speaker changed to '{new_out_name}' [{new_out_type}]"

        # --- Input (microphone / earbuds mic) endpoint ---
        in_ep = get_default_input_endpoint()
        if not in_ep.get("available"):
            if not self._input_endpoint_unavailable:
                prev_in_name = self._device_name
                prev_in_type = self._input_device_type
                self._input_endpoint_unavailable = True
                if prev_in_type == "bluetooth":
                    tracker.record_event(
                        "BT_AUDIO_DISCONNECTED",
                        f"Bluetooth microphone '{prev_in_name}' disconnected.",
                    )
                tracker.record_event(
                    "MIC_DEVICE_UNAVAILABLE",
                    f"No default microphone available (was '{prev_in_name}').",
                )
                with self._telemetry_lock:
                    self._last_device_change_event = f"Microphone unavailable (was '{prev_in_name}')"
        else:
            new_in_id = in_ep.get("id")
            new_in_name = in_ep.get("name") or "Default System Microphone"
            new_in_type = in_ep.get("type") or "unknown"
            if self._input_device_id is None and not self._input_endpoint_unavailable:
                self._input_device_id = new_in_id
                if self._input_device_type == "unknown" and new_in_type in ("bluetooth", "built_in"):
                    self._input_device_type = new_in_type
            elif self._input_endpoint_unavailable or (new_in_id != self._input_device_id):
                prev_in_name = self._device_name
                prev_in_type = self._input_device_type
                was_unavailable = self._input_endpoint_unavailable
                self._input_endpoint_unavailable = False
                if prev_in_type == "bluetooth" and new_in_type != "bluetooth":
                    tracker.record_event(
                        "BT_AUDIO_DISCONNECTED",
                        f"Bluetooth microphone '{prev_in_name}' disconnected; switching to '{new_in_name}'.",
                    )
                elif new_in_type == "bluetooth" and prev_in_type != "bluetooth":
                    tracker.record_event(
                        "BT_AUDIO_CONNECTED",
                        f"Bluetooth microphone '{new_in_name}' connected as default input.",
                    )
                tracker.record_event(
                    "DEFAULT_MIC_CHANGED",
                    f"Default microphone changed: '{prev_in_name}' [{prev_in_type}] -> '{new_in_name}' [{new_in_type}].",
                )
                with self._telemetry_lock:
                    self._last_device_change_event = f"Default mic changed to '{new_in_name}' [{new_in_type}]"
                recovery_reason = "device_reconnected" if was_unavailable else "default_input_changed"

        return recovery_reason

    def _watchdog_loop(self) -> None:
        """Lightweight health monitor checking for PortAudio errors, stalls, device changes, or stopped worker."""
        com_initialized = False
        try:
            try:
                import comtypes
                comtypes.CoInitialize()
                com_initialized = True
            except Exception:
                pass

            while self._running and not self._stop_event.is_set():
                if self._stop_event.wait(timeout=1.0):
                    break
                if not self._running:
                    break

                # Emit any deferred callback status error outside the real-time audio callback
                pending_status = self._pending_status_alert
                if pending_status:
                    self._pending_status_alert = None
                    DiagnosticTracker.get_instance().record_event(
                        "MIC_STREAM_ERROR",
                        f"PortAudio callback reported status: {pending_status}",
                    )

                # Monitor worker thread health (never reloads Vosk)
                if self._thread is None or not self._thread.is_alive():
                    DiagnosticTracker.get_instance().record_event(
                        "MIC_WORKER_STOPPED",
                        "Audio worker thread stopped unexpectedly while running; restarting worker.",
                    )
                    self._start_worker_thread()

                now = time.monotonic()

                # Lightweight throttled device-change polling (Bluetooth / default endpoint switches)
                device_switch_reason: Optional[str] = None
                if (now - self._last_device_poll_monotonic) >= self._device_poll_interval_seconds:
                    self._last_device_poll_monotonic = now
                    device_switch_reason = self._poll_audio_devices()

                # Intentional mute / shutdown never triggers false recovery
                if self._muted or self._stop_event.is_set():
                    continue

                if device_switch_reason:
                    self._recover_stream(device_switch_reason)
                    continue

                active, _stopped = self._check_stream_flags()
                frame_age = (now - self._last_frame_monotonic) if self._last_frame_monotonic > 0 else 0.0

                if self._stream_finished_unexpectedly:
                    DiagnosticTracker.get_instance().record_event(
                        "MIC_STREAM_STALLED",
                        f"Microphone stream terminated unexpectedly (last_frame_age={frame_age:.2f}s).",
                    )
                    self._recover_stream("finished_unexpectedly")
                elif not active:
                    DiagnosticTracker.get_instance().record_event(
                        "MIC_STREAM_STALLED",
                        f"Microphone stream is inactive (last_frame_age={frame_age:.2f}s).",
                    )
                    self._recover_stream("stream_inactive")
                elif frame_age >= self.stall_timeout_seconds:
                    DiagnosticTracker.get_instance().record_event(
                        "MIC_STREAM_STALLED",
                        f"No microphone frames received for {frame_age:.2f}s (>= {self.stall_timeout_seconds:.1f}s).",
                    )
                    self._recover_stream("frame_stall")
        finally:
            if com_initialized:
                try:
                    import comtypes
                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def get_live_audio_stats(self) -> dict:
        """Returns instantaneous telemetry of the active microphone stream and detector."""
        now = time.monotonic()
        first_pending = self.clap_detector.first_clap_time is not None
        first_elapsed_ms = (now - self.clap_detector.first_clap_time) * 1000 if first_pending else 0.0
        active_trigger = Settings.WAKE_TRIGGER
        stream_active, stream_stopped = self._check_stream_flags()
        worker_alive = bool(self._thread is not None and self._thread.is_alive())
        last_frame_age_s = (
            round(max(0.0, now - self._last_frame_monotonic), 2)
            if self._last_frame_monotonic > 0
            else None
        )
        with self._telemetry_lock:
            reopen_count = self._stream_reopen_count
            last_rec_time = self._last_recovery_time
            consec_fails = self._consecutive_recovery_failures
            device_reconn_count = self._device_reconnection_count
            last_dev_event = self._last_device_change_event

        return {
            "device_name": self._device_name,
            "device_index": self._device_index,
            "input_device_id": self._input_device_id,
            "input_device_type": self._input_device_type,
            "output_device_id": self._output_device_id,
            "output_device_name": self._output_device_name,
            "output_device_type": self._output_device_type,
            "device_reconnection_count": device_reconn_count,
            "last_device_change_event": last_dev_event,
            "stream_active": stream_active,
            "stream_stopped": stream_stopped,
            "worker_alive": worker_alive,
            "frame_count": self._frame_count,
            "last_frame_monotonic": round(self._last_frame_monotonic, 3),
            "last_frame_age_s": last_frame_age_s,
            "last_portaudio_status": self._last_portaudio_status,
            "callback_error_count": self._callback_error_count,
            "stream_reopen_count": reopen_count,
            "last_recovery_time": last_rec_time,
            "consecutive_recovery_failures": consec_fails,
            "mode": self.mode.value if hasattr(self.mode, 'value') else str(self.mode),
            "muted": self._muted,
            "wake_trigger": active_trigger,
            "vosk_loaded": self.wake_detector is not None and self.wake_detector.model is not None,
            "last_heard_text": self.wake_detector.last_heard_text if self.wake_detector else "",
            "last_rejection_reason": self.wake_detector.last_rejection_reason if self.wake_detector else self.clap_detector.last_rejection_reason,
            "last_event_label": self.wake_detector.last_event_label if self.wake_detector else self.clap_detector.last_event_label,
            "ambient_rms": round(float(self.wake_detector.last_rms if (self.wake_detector and self.wake_detector.last_rms > 0) else self.clap_detector.background_rms), 1),
            "current_peak": round(float(self.wake_detector.last_peak if (self.wake_detector and self.wake_detector.last_peak > 0) else self.clap_detector.last_peak), 1),
            "current_rms": round(float(self.wake_detector.last_rms if (self.wake_detector and self.wake_detector.last_rms > 0) else self.clap_detector.last_rms), 1),
            # Clap detector telemetry (for backwards compatibility)
            "peak_threshold": float(self.clap_detector.peak_threshold),
            "min_interval_ms": int(self.clap_detector.min_interval * 1000),
            "max_interval_ms": int(self.clap_detector.max_interval * 1000),
            "first_clap_pending": first_pending,
            "first_clap_elapsed_ms": round(first_elapsed_ms, 1),
            "last_interval_ms": round(float(self.clap_detector.last_interval_ms), 1),
        }

    def stop(self):
        """Cleanly terminates capture, interrupts watchdog/recovery, and releases microphone hardware."""
        self._running = False
        self._stop_event.set()
        self._safe_close_stream()
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive() and self._watchdog_thread is not threading.current_thread():
            self._watchdog_thread.join(timeout=2.0)
        self._watchdog_thread = None
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)
            DiagnosticTracker.get_instance().record_event("MIC_WORKER_STOPPED", "Audio worker stopped cleanly on shutdown.")
        print("[Audio] Microphone hardware released cleanly.")

    def mute(self):
        self._muted = True
        self.set_mode(AudioMode.MUTED)
        print("[Audio] Microphone muted.")

    def unmute(self):
        self._muted = False
        self._last_frame_monotonic = time.monotonic()
        self.set_mode(AudioMode.STANDBY)
        print("[Audio] Microphone unmuted. Returning to standby.")

    def is_muted(self) -> bool:
        return self._muted

    def set_mode(self, mode: AudioMode):
        """Thread-safe transition between operational audio modes."""
        self.mode = mode
        now = time.monotonic()

        if mode == AudioMode.LISTENING:
            self.speech_frames = []
            self.speech_started = False
            self.last_speech_time = now
            self.listen_start_time = now
            self._flush_queue()

        elif mode == AudioMode.STANDBY:
            self.speech_frames.clear()
            self._preroll_buffer.clear()
            self.clap_detector.reset()
            self.wake_detector.reset()

        elif mode == AudioMode.SPEAKING:
            self._interrupt_frames.clear()
            self._last_interrupt_check = now

    def _flush_queue(self):
        """Empties pending audio queue frames to avoid processing stale audio."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def play_ready_tone(self):
        """
        Plays short, crisp confirmation tone (1200 Hz for 90ms) exactly ONCE.
        Aligns chime suppression with actual playback completion so Ravi can
        speak immediately without losing his first word.
        """
        try:
            self._chime_active = True
            DiagnosticTracker.get_instance().record_event("READY_CHIME", "Played 1200Hz ready tone. Draining microphone queue.")
            winsound.Beep(1200, 90)
        except Exception:
            pass
        finally:
            # Speaker sound and room reverb decay takes ~50ms
            self._ignore_until = time.monotonic() + 0.05
            self._chime_active = False
            self._flush_queue()
            self._preroll_buffer.clear()

    def play_sleep_tone(self):
        """Subtle lower tone indicating return to clap standby."""
        try:
            winsound.Beep(650, 70)
        except Exception:
            pass

    def _audio_callback(self, indata, frames, time_info, status):
        """Low-latency non-blocking callback from sounddevice; pushes raw audio blocks."""
        self._frame_count += 1
        self._last_frame_monotonic = time.monotonic()
        if status:
            self._callback_error_count += 1
            status_str = str(status)
            self._last_portaudio_status = status_str
            self._pending_status_alert = status_str
        if not self._running or self._muted or self._chime_active:
            return
        try:
            self._queue.put_nowait(indata.copy())
        except queue.Full:
            pass

    def _worker_loop(self):
        """Continuous frame processing loop with acoustic state filters."""
        while self._running:
            try:
                frame_data = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            now = time.monotonic()

            if self._muted or self._chime_active or now < self._ignore_until:
                continue

            # -------------------------------------------------------------
            # Mode 1: STANDBY (Listening for Spoken Name "Adam" or Claps)
            # -------------------------------------------------------------
            if self.mode == AudioMode.STANDBY:
                if Settings.WAKE_TRIGGER == "claps":
                    detected = self.clap_detector.process_frame(frame_data)
                    if detected:
                        print("\n[Audio] Two distinct claps confirmed! Waking up...")
                        # 1. Play ready tone exactly ONCE
                        self.play_ready_tone()

                        # 2. Transition immediately to LISTENING
                        self.set_mode(AudioMode.LISTENING)

                        # 3. Notify daemon
                        if self.on_clap_detected:
                            self.on_clap_detected()
                else:
                    # Default: Spoken name wake word ("Adam", "Hey Adam")
                    wake_res = self.wake_detector.process_frame(frame_data)
                    if wake_res is not None:
                        action_type, command_text, raw_pcm = wake_res
                        if action_type == "WAKE_ONLY":
                            print("\n[Audio] Spoken wake word 'Adam' detected! Replying 'Yes, sir?'...")
                            if self.on_wake_only:
                                threading.Thread(target=self.on_wake_only, daemon=True, name="ADAM_WakeOnly").start()
                        elif action_type == "WAKE_COMMAND":
                            print(f"\n[Audio] Spoken wake command detected in one breath: '{command_text}'")
                            if self.on_wake_command:
                                threading.Thread(target=self.on_wake_command, args=(command_text, raw_pcm), daemon=True, name="ADAM_WakeCmd").start()

            # -------------------------------------------------------------
            # Mode 2: LISTENING (Capturing User Speech)
            # -------------------------------------------------------------
            elif self.mode == AudioMode.LISTENING:
                samples = frame_data.astype(np.float32)
                rms = np.sqrt(np.mean(samples ** 2))
                raw_bytes = frame_data.tobytes()

                # Keep rolling pre-roll buffer when quiet
                if not self.speech_started:
                    self._preroll_buffer.append(raw_bytes)

                # Check for voice activity onset
                if rms > self.speech_energy_threshold:
                    if not self.speech_started:
                        self.speech_started = True
                        DiagnosticTracker.get_instance().record_event("SPEECH_START", f"Voice activity detected (RMS={rms:.0f}).")
                        # Prepend pre-roll buffer to preserve unvoiced initial consonants!
                        self.speech_frames.extend(self._preroll_buffer)
                    self.last_speech_time = now
                    self.speech_frames.append(raw_bytes)

                elif self.speech_started:
                    # Collect intra-sentence pauses
                    self.speech_frames.append(raw_bytes)

                    # Silence endpointing: speech occurred and followed by 1.2s silence
                    if now - self.last_speech_time > 1.2:
                        raw_pcm = b"".join(self.speech_frames)
                        self.speech_frames = []
                        self.speech_started = False
                        self.set_mode(AudioMode.PROCESSING)
                        DiagnosticTracker.get_instance().record_event(
                            "SPEECH_END",
                            f"Speech endpoint reached ({len(raw_pcm) / 32000:.2f}s audio). Routing to transcription."
                        )
                        if self.on_speech_captured:
                            self.on_speech_captured(raw_pcm)

                # Standby timeout: if no speech begins within 12 seconds
                elif now - self.listen_start_time > 12.0:
                    print("[Audio] Listening timed out with no speech. Returning to standby.")
                    self.play_sleep_tone()
                    self.set_mode(AudioMode.STANDBY)

            # -------------------------------------------------------------
            # Mode 3: SPEAKING (Monitoring for "Adam, stop" interruption)
            # -------------------------------------------------------------
            elif self.mode == AudioMode.SPEAKING:
                # Discard frames unless user speaks an interruption command
                samples = frame_data.astype(np.float32)
                rms = np.sqrt(np.mean(samples ** 2))

                # User speaking over assistant needs to exceed energy threshold
                if rms > self.speech_energy_threshold * 1.3:
                    self._interrupt_frames.append(frame_data.tobytes())

                    # Every ~0.5s of speech, check if user said "stop"
                    if now - self._last_interrupt_check > 0.5 and len(self._interrupt_frames) >= 15:
                        self._last_interrupt_check = now
                        chunk = b"".join(self._interrupt_frames)
                        threading.Thread(target=self._check_interruption_chunk, args=(chunk,), daemon=True).start()
                else:
                    if len(self._interrupt_frames) > 0 and now - self._last_interrupt_check > 0.8:
                        self._interrupt_frames.clear()

    def _check_interruption_chunk(self, pcm_bytes: bytes):
        """Checks if speech captured during playback is an interruption command."""
        text = self.transcribe_audio(pcm_bytes)
        if text:
            # Check for stop phrases
            if re.search(r"\b(?:adam\s*,?\s*)?(?:stop|shut\s*up|quiet|hush|cancel|pause)\b", text, re.I):
                print(f"\n[Audio] Spoken interruption detected: \"{text}\" -> Halting speech!")
                DiagnosticTracker.get_instance().record_event("INTERRUPTED", f"Interruption keyword detected in \"{text}\". Halting playback.")
                if self.on_interrupt:
                    self.on_interrupt()
                self._interrupt_frames.clear()

    def transcribe_audio(self, raw_pcm_bytes: bytes) -> Optional[str]:
        """Transcribes raw 16kHz 16-bit mono PCM bytes using SpeechRecognition."""
        if not raw_pcm_bytes or len(raw_pcm_bytes) < 4000:
            return None

        try:
            audio_data = sr.AudioData(raw_pcm_bytes, SAMPLE_RATE, 2)
            # Google Web Speech API (free, reliable, zero browser needed)
            text = self.recognizer.recognize_google(audio_data)
            return text.strip()
        except sr.UnknownValueError:
            return None
        except Exception as e:
            print(f"[Audio] Transcription error: {e}")
            return None
