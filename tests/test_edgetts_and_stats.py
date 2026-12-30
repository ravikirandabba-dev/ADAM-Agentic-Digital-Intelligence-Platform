import pytest
from adam.audio import UnifiedAudioPipeline, AudioMode
from adam.voice import UnifiedVoiceManager, EdgeTTSVoiceEngine, WindowsSAPIVoiceEngine
from adam.config import Settings

def test_live_audio_stats_structure():
    pipeline = UnifiedAudioPipeline()
    stats = pipeline.get_live_audio_stats()
    assert "device_name" in stats
    assert "frame_count" in stats
    assert "ambient_rms" in stats
    assert "current_peak" in stats
    assert "peak_threshold" in stats
    assert "min_interval_ms" in stats
    assert "max_interval_ms" in stats
    assert "last_rejection_reason" in stats
    assert stats["min_interval_ms"] == 150
    assert stats["max_interval_ms"] == 850
    assert stats["peak_threshold"] == 3000.0

def test_edge_tts_candidate_voices():
    voices = EdgeTTSVoiceEngine.CANDIDATE_VOICES
    assert "guy" in voices
    assert "ryan" in voices
    assert voices["guy"]["name"] == "en-US-GuyNeural"
    assert voices["ryan"]["name"] == "en-GB-RyanNeural"
    assert voices["guy"]["cloud_hosted"] is True

def test_unified_voice_manager_edge_tts():
    UnifiedVoiceManager.set_active_provider("edge_tts", "en-US-GuyNeural")
    desc = UnifiedVoiceManager.get_active_voice_description()
    assert "Edge Neural" in desc or "Guy" in desc
