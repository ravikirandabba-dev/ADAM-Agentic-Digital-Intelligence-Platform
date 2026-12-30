import pytest
import asyncio
from adam.voice import ElevenLabsVoiceEngine, CancellationToken
from adam.config import Settings


@pytest.mark.asyncio
async def test_voice_verify_missing_key(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "")
    success, details = await ElevenLabsVoiceEngine.verify_voice_access()
    assert success is False
    assert details["error"] == "MISSING_KEY"


def test_cancellation_token():
    token = CancellationToken()
    assert token.is_cancelled is False
    token.cancel()
    assert token.is_cancelled is True


@pytest.mark.asyncio
async def test_stream_speech_requires_key(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "")
    with pytest.raises(ValueError, match="ElevenLabs API key not configured"):
        async for _ in ElevenLabsVoiceEngine.stream_speech("Hello", "turn_1"):
            pass
