import pytest
from adam.config import Settings


def test_settings_user_defaults():
    assert Settings.USER_NAME == "Ravi"
    assert Settings.USER_TIMEZONE == "Asia/Kolkata"
    assert Settings.ELEVENLABS_VOICE_ID == "mZ8K1MPRiT5wDQaasg3i"


def test_safe_status_never_exposes_secrets():
    status = Settings.get_safe_status()

    # Verify no raw API keys are present in dictionary
    for k, v in status.items():
        assert "key" not in k.lower() or isinstance(v, bool)

    # Ensure status dictionary includes safe readiness info
    assert "voice" in status
    assert status["voice"]["voice_id"] == "mZ8K1MPRiT5wDQaasg3i"
    assert isinstance(status["voice"]["ready"], bool)
    assert status["user_name"] == "Ravi"
    assert status["timezone"] == "Asia/Kolkata"


def test_voice_readiness_without_key(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "")
    ready, msg = Settings.check_voice_readiness()
    assert ready is False
    assert "missing" in msg.lower()
