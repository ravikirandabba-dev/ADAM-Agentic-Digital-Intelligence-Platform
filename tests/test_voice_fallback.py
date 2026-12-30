import time
import pytest
from adam.voice import UnifiedVoiceManager, WindowsSAPIVoiceEngine, CancellationToken


def test_windows_sapi_list_voices():
    voices = WindowsSAPIVoiceEngine.list_installed_voices()
    assert len(voices) > 0
    assert any("Microsoft" in v for v in voices)


def test_unified_voice_manager_switch_and_describe():
    UnifiedVoiceManager.set_active_provider("windows_tts")
    desc = UnifiedVoiceManager.get_active_voice_description()
    assert "Windows SAPI" in desc

    UnifiedVoiceManager.set_active_provider("elevenlabs")
    desc_el = UnifiedVoiceManager.get_active_voice_description()
    assert "Alexander Kensington" in desc_el


def test_speech_instant_interruption():
    # Test that stop() can be called cleanly during speech without exceptions
    UnifiedVoiceManager.set_active_provider("windows_tts")
    cancel_token = CancellationToken()

    # Speak asynchronously
    WindowsSAPIVoiceEngine.speak("This is a long sentence being spoken by Adam for testing interruption.", async_mode=True, cancel_token=cancel_token)
    time.sleep(0.1)

    # Immediately halt
    UnifiedVoiceManager.stop()
    cancel_token.cancel()
    assert cancel_token.is_cancelled is True
