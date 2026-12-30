import time
import numpy as np
import pytest
from adam.audio import TwoClapDetector, UnifiedAudioPipeline, AudioMode, BLOCK_SIZE


def test_two_clap_detector_requires_two_claps():
    detector = TwoClapDetector(min_interval=0.15, max_interval=0.70, peak_threshold=3000.0, crest_factor=3.0)

    # 1. Background quiet frames
    quiet_frame = np.random.randint(-100, 100, size=BLOCK_SIZE, dtype=np.int16)
    for _ in range(5):
        assert detector.process_frame(quiet_frame) is False

    # 2. Clap 1: sharp impulse spike
    spike_frame = np.zeros(BLOCK_SIZE, dtype=np.int16)
    spike_frame[20] = 18000
    spike_frame[21] = -12000

    # Clap 1 should NOT trigger wake
    assert detector.process_frame(spike_frame) is False
    assert detector.first_clap_time is not None

    # 3. Echo / reverberation at 50ms (< 150ms min_interval) must be REJECTED
    time.sleep(0.05)
    echo_frame = np.zeros(BLOCK_SIZE, dtype=np.int16)
    echo_frame[10] = 14000
    assert detector.process_frame(echo_frame) is False
    # State should still be waiting for valid 2nd clap
    assert detector.first_clap_time is not None

    # 4. Valid Clap 2 at 250ms (within 150-700ms window) MUST trigger wake!
    time.sleep(0.20)
    clap2_frame = np.zeros(BLOCK_SIZE, dtype=np.int16)
    clap2_frame[15] = 17000
    clap2_frame[16] = -11000
    assert detector.process_frame(clap2_frame) is True
    # State should now be reset
    assert detector.first_clap_time is None


def test_two_clap_detector_silent_timeout_on_single_clap():
    # Use very short max_interval for fast test
    detector = TwoClapDetector(min_interval=0.05, max_interval=0.20, peak_threshold=3000.0, crest_factor=3.0)

    spike_frame = np.zeros(BLOCK_SIZE, dtype=np.int16)
    spike_frame[20] = 18000

    # Clap 1
    assert detector.process_frame(spike_frame) is False
    assert detector.first_clap_time is not None

    # Wait past max_interval (0.25s > 0.20s)
    time.sleep(0.25)

    # Next quiet frame should silently expire Clap 1
    quiet_frame = np.zeros(BLOCK_SIZE, dtype=np.int16)
    assert detector.process_frame(quiet_frame) is False
    assert detector.first_clap_time is None


def test_two_clap_detector_rejects_continuous_tone():
    detector = TwoClapDetector(peak_threshold=3000.0, crest_factor=3.0)

    # Continuous sine wave (speech vowel or music has low crest factor: peak/rms ~ 1.4)
    t = np.linspace(0, 0.032, BLOCK_SIZE)
    sine_frame = (np.sin(2 * np.pi * 440 * t) * 5000).astype(np.int16)

    # Should NOT trigger
    assert detector.process_frame(sine_frame) is False


def test_audio_pipeline_lifecycle_and_mic_release():
    pipeline = UnifiedAudioPipeline()
    assert pipeline.mode == AudioMode.STANDBY

    pipeline.start()
    assert pipeline._running is True

    # Test mode transitions
    pipeline.set_mode(AudioMode.LISTENING)
    assert pipeline.mode == AudioMode.LISTENING

    pipeline.set_mode(AudioMode.STANDBY)
    assert pipeline.mode == AudioMode.STANDBY

    # Test tones
    pipeline.play_ready_tone()
    pipeline.play_sleep_tone()

    # Clean release of hardware
    pipeline.stop()
    assert pipeline._running is False
    assert pipeline._stream is None
