import time
import numpy as np
import pytest
import win32com.client
from adam.audio import WakeWordDetector, UnifiedAudioPipeline, AudioMode, BLOCK_SIZE


def synth_pcm(text: str) -> bytes:
    """Synthesizes 16kHz 16-bit mono PCM bytes using Windows SAPI SpMemoryStream."""
    voice = win32com.client.Dispatch("SAPI.SpVoice")
    stream = win32com.client.Dispatch("SAPI.SpMemoryStream")
    stream.Format.Type = 22  # SAFT16kHz16BitMono
    voice.AudioOutputStream = stream
    voice.Speak(text)
    return bytes(stream.GetData())


def feed_audio_to_detector(detector: WakeWordDetector, pcm_bytes: bytes, silence_seconds: float = 0.65):
    """Feeds PCM bytes followed by silence into WakeWordDetector in 32ms frames."""
    audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
    silence_samples = int(16000 * silence_seconds)
    quiet_samples = np.random.randint(-40, 40, size=silence_samples, dtype=np.int16)
    full_audio = np.concatenate([audio_int16, quiet_samples])

    detector.reset()
    sim_time = 1000.0
    result = None

    for i in range(0, len(full_audio), BLOCK_SIZE):
        chunk = full_audio[i:i+BLOCK_SIZE]
        if len(chunk) < BLOCK_SIZE:
            chunk = np.pad(chunk, (0, BLOCK_SIZE - len(chunk)))
        sim_time += 0.032
        res = detector.process_frame(chunk, timestamp=sim_time)
        if res is not None:
            result = res
            break

    return result


def test_wake_detector_loads_model():
    detector = WakeWordDetector()
    assert detector.model is not None, "Vosk model must be loaded"
    assert detector.speech_started is False
    assert detector.last_event_label == "STANDBY"


def test_wake_detector_solitary_adam():
    detector = WakeWordDetector()
    pcm = synth_pcm("adam")
    result = feed_audio_to_detector(detector, pcm)

    assert result is not None, "Expected wake trigger on 'adam'"
    action_type, command_text, raw_pcm = result
    assert action_type == "WAKE_ONLY"
    assert command_text == ""
    assert len(raw_pcm) > 0


def test_wake_detector_rejects_non_starting_adam():
    detector = WakeWordDetector()
    pcm = synth_pcm("i spoke to adam yesterday")
    result = feed_audio_to_detector(detector, pcm)

    # Must be silently ignored since it doesn't start with Adam
    assert result is None
    assert detector.last_event_label == "WAKE_IGNORED"


def test_wake_pattern_matching_variations():
    detector = WakeWordDetector()

    # Direct regex check on various phrases
    m1 = detector.wake_pattern.match("adam")
    assert m1 is not None and "adam"[m1.end():].strip() == ""

    m2 = detector.wake_pattern.match("hey adam")
    assert m2 is not None and "hey adam"[m2.end():].strip() == ""

    m3 = detector.wake_pattern.match("adam open notepad")
    assert m3 is not None and "adam open notepad"[m3.end():].strip() == "open notepad"

    m4 = detector.wake_pattern.match("hey adam, open notepad")
    assert m4 is not None and "hey adam, open notepad"[m4.end():].strip() == "open notepad"

    m5 = detector.wake_pattern.match("i spoke to adam yesterday")
    assert m5 is None, "'i spoke to adam' must not match at start"

    m6 = detector.wake_pattern.match("what is 25 times 4")
    assert m6 is None


def test_pipeline_integration_with_wake_detector():
    pipeline = UnifiedAudioPipeline()
    assert pipeline.mode == AudioMode.STANDBY
    assert pipeline.wake_detector is not None

    stats = pipeline.get_live_audio_stats()
    assert stats["wake_trigger"] == "spoken_name"
    assert stats["vosk_loaded"] is True
    assert stats["mode"] == "standby"
