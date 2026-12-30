"""
Configuration Management for ADAM.
Loads local environment variables and validates provider configuration.
Ensures sensitive credentials are NEVER logged, serialized, or exposed in output.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from dotenv import load_dotenv

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# Load .env if present
if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=True)


def _parse_bool_env(name: str, default: bool) -> bool:
    """Safely parses a boolean environment variable with fallback to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int_env(name: str, default: int, *, min_value: int, max_value: int) -> int:
    """Safely parses and bounds an integer environment variable with fallback to default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


def get_default_vosk_model_path() -> str:
    """Returns the portable default path to the offline Vosk small English model."""
    return str(Path.home() / ".cache" / "vosk" / "vosk-model-small-en-us-0.15")


def _resolve_vosk_model_path() -> str:
    """Resolves VOSK_MODEL_PATH from environment or falls back to the portable default."""
    raw = os.getenv("VOSK_MODEL_PATH")
    if raw is not None and raw.strip():
        return raw.strip()
    return get_default_vosk_model_path()


class Settings:
    # User Profile
    USER_NAME: str = os.getenv("USER_NAME", "Ravi")
    USER_TIMEZONE: str = os.getenv("USER_TIMEZONE", "Asia/Kolkata")

    # ElevenLabs Voice Configuration
    # Exact Voice: Alexander Kensington – Studio Quality
    ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "mZ8K1MPRiT5wDQaasg3i")
    ELEVENLABS_MODEL_ID: str = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")

    @classmethod
    def get_elevenlabs_api_key(cls) -> Optional[str]:
        """Returns the private ElevenLabs API key, or None if not set or placeholder."""
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key or "your_elevenlabs_api_key" in key:
            return None
        return key

    # Conversation Model Provider: 'gemini', 'openai', 'anthropic', 'local', or 'none'
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "none").lower()

    # Model Keys (Retrieved dynamically, never exposed)
    @classmethod
    def get_gemini_api_key(cls) -> Optional[str]:
        k = os.getenv("GEMINI_API_KEY", "").strip()
        return k if k and "your_" not in k else None

    @classmethod
    def get_openai_api_key(cls) -> Optional[str]:
        k = os.getenv("OPENAI_API_KEY", "").strip()
        return k if k and "your_" not in k else None

    @classmethod
    def get_anthropic_api_key(cls) -> Optional[str]:
        k = os.getenv("ANTHROPIC_API_KEY", "").strip()
        return k if k and "your_" not in k else None

    # Model IDs
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
    LOCAL_MODEL_URL: str = os.getenv("LOCAL_MODEL_URL", "http://localhost:11434")
    LOCAL_MODEL_NAME: str = os.getenv("LOCAL_MODEL_NAME", "llama3.2")

    # Hybrid Model Router / Local Ollama Fallback Defaults (no network connection made here)
    LLM_FALLBACK_ENABLED: bool = _parse_bool_env("LLM_FALLBACK_ENABLED", True)
    OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "2m").strip() or "2m"
    OLLAMA_NUM_CTX: int = _parse_int_env("OLLAMA_NUM_CTX", 4096, min_value=512, max_value=32768)
    OLLAMA_THINK: bool = _parse_bool_env("OLLAMA_THINK", False)
    OLLAMA_TIMEOUT_SECONDS: int = _parse_int_env("OLLAMA_TIMEOUT_SECONDS", 75, min_value=15, max_value=180)
    GEMINI_COOLDOWN_SECONDS: int = _parse_int_env("GEMINI_COOLDOWN_SECONDS", 120, min_value=10, max_value=3600)

    # Speech Recognition
    STT_PROVIDER: str = os.getenv("STT_PROVIDER", "browser")

    # Wake Word Trigger Configuration ('spoken_name' is default; 'claps' disabled)
    WAKE_TRIGGER: str = os.getenv("WAKE_TRIGGER", "spoken_name").lower()
    WAKE_WORDS: str = os.getenv("WAKE_WORDS", "adam,hey adam")
    VOSK_MODEL_PATH: str = _resolve_vosk_model_path()

    # Deprecated Two-Clap Wake Detection Parameters (maintained for test backward compatibility)
    CLAP_MIN_INTERVAL: float = float(os.getenv("CLAP_MIN_INTERVAL", "0.15"))
    CLAP_MAX_INTERVAL: float = float(os.getenv("CLAP_MAX_INTERVAL", "0.85"))
    CLAP_PEAK_THRESHOLD: float = float(os.getenv("CLAP_PEAK_THRESHOLD", "3000.0"))

    # Text-to-Speech Output Provider: 'edge_tts' (free Microsoft neural), 'elevenlabs', or 'windows_tts'
    ACTIVE_TTS_PROVIDER: str = os.getenv("ACTIVE_TTS_PROVIDER", "edge_tts").lower()
    # High-quality neural voices: 'en-US-GuyNeural' (ChatGPT style), 'en-GB-RyanNeural' (Jarvis style)
    EDGE_TTS_VOICE: str = os.getenv("EDGE_TTS_VOICE", "en-US-GuyNeural")

    # Network / Server
    ADAM_HOST: str = os.getenv("ADAM_HOST", "127.0.0.1")
    ADAM_PORT: int = int(os.getenv("ADAM_PORT", "8000"))

    @classmethod
    def reload(cls) -> None:
        """Reload configuration from disk."""
        if ENV_FILE.exists():
            override = "PYTEST_CURRENT_TEST" not in os.environ
            load_dotenv(dotenv_path=ENV_FILE, override=override)
            cls.USER_NAME = os.getenv("USER_NAME", "Ravi")
            cls.USER_TIMEZONE = os.getenv("USER_TIMEZONE", "Asia/Kolkata")
            cls.ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "mZ8K1MPRiT5wDQaasg3i")
            cls.ELEVENLABS_MODEL_ID = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
            cls.LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower()
            cls.GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
            cls.OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            cls.ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
            cls.LOCAL_MODEL_URL = os.getenv("LOCAL_MODEL_URL", "http://localhost:11434")
            cls.LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "llama3.2")
            cls.LLM_FALLBACK_ENABLED = _parse_bool_env("LLM_FALLBACK_ENABLED", True)
            cls.OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "2m").strip() or "2m"
            cls.OLLAMA_NUM_CTX = _parse_int_env("OLLAMA_NUM_CTX", 4096, min_value=512, max_value=32768)
            cls.OLLAMA_THINK = _parse_bool_env("OLLAMA_THINK", False)
            cls.OLLAMA_TIMEOUT_SECONDS = _parse_int_env("OLLAMA_TIMEOUT_SECONDS", 75, min_value=15, max_value=180)
            cls.GEMINI_COOLDOWN_SECONDS = _parse_int_env("GEMINI_COOLDOWN_SECONDS", 120, min_value=10, max_value=3600)
            cls.STT_PROVIDER = os.getenv("STT_PROVIDER", "browser")
            cls.WAKE_TRIGGER = os.getenv("WAKE_TRIGGER", "spoken_name").lower()
            cls.WAKE_WORDS = os.getenv("WAKE_WORDS", "adam,hey adam")
            cls.VOSK_MODEL_PATH = _resolve_vosk_model_path()
            cls.CLAP_MIN_INTERVAL = float(os.getenv("CLAP_MIN_INTERVAL", "0.15"))
            cls.CLAP_MAX_INTERVAL = float(os.getenv("CLAP_MAX_INTERVAL", "0.85"))
            cls.CLAP_PEAK_THRESHOLD = float(os.getenv("CLAP_PEAK_THRESHOLD", "3000.0"))
            cls.ACTIVE_TTS_PROVIDER = os.getenv("ACTIVE_TTS_PROVIDER", "edge_tts").lower()
            cls.EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "en-US-GuyNeural")

    @classmethod
    def check_voice_readiness(cls) -> Tuple[bool, str]:
        """Validates if ElevenLabs is ready for speech generation."""
        key = cls.get_elevenlabs_api_key()
        if not key:
            return (
                False,
                "ElevenLabs API key is missing in .env. Please set ELEVENLABS_API_KEY to test speech output."
            )
        if not cls.ELEVENLABS_VOICE_ID:
            return (
                False,
                "ElevenLabs Voice ID is missing. Expected 'mZ8K1MPRiT5wDQaasg3i' for Alexander Kensington."
            )
        return True, "ElevenLabs voice configuration is complete."

    @classmethod
    def get_safe_status(cls) -> Dict[str, Any]:
        """
        Returns sanitized runtime configuration.
        GUARANTEE: No secret credentials or keys are ever included.
        """
        voice_ready, voice_msg = cls.check_voice_readiness()
        return {
            "user_name": cls.USER_NAME,
            "timezone": cls.USER_TIMEZONE,
            "voice": {
                "voice_id": cls.ELEVENLABS_VOICE_ID,
                "voice_name": "Alexander Kensington – Studio Quality",
                "model_id": cls.ELEVENLABS_MODEL_ID,
                "api_key_configured": bool(cls.get_elevenlabs_api_key()),
                "status_message": voice_msg,
                "ready": voice_ready,
            },
            "conversation_model": {
                "active_provider": cls.LLM_PROVIDER,
                "fallback_enabled": cls.LLM_FALLBACK_ENABLED,
                "gemini_cooldown_seconds": cls.GEMINI_COOLDOWN_SECONDS,
                "ollama_keep_alive": cls.OLLAMA_KEEP_ALIVE,
                "ollama_num_ctx": cls.OLLAMA_NUM_CTX,
                "ollama_think": cls.OLLAMA_THINK,
                "ollama_timeout_seconds": cls.OLLAMA_TIMEOUT_SECONDS,
                "gemini_configured": bool(cls.get_gemini_api_key()),
                "openai_configured": bool(cls.get_openai_api_key()),
                "anthropic_configured": bool(cls.get_anthropic_api_key()),
            },
            "stt_provider": cls.STT_PROVIDER,
            "wake_trigger": cls.WAKE_TRIGGER,
            "active_tts_provider": cls.ACTIVE_TTS_PROVIDER,
            "edge_tts_voice": cls.EDGE_TTS_VOICE,
            "env_file_exists": ENV_FILE.exists()
        }
