"""
Unified Voice Engine for ADAM.
Supports:
1. ElevenLabs Voice (Alexander Kensington – Studio Quality, mZ8K1MPRiT5wDQaasg3i)
2. Windows SAPI5 Voice (Microsoft David Desktop / Microsoft Zira Desktop)
Handles graceful automatic fallback when ElevenLabs returns HTTP 402 (payment required),
remembers the user's voice choice without repeated failing requests,
and supports instant speech interruption.
"""

import os
import time
import asyncio
import threading
from typing import AsyncGenerator, Dict, Any, Optional, Tuple
from pathlib import Path
import httpx
import win32com.client
from adam.config import Settings
from adam.diagnostics import DiagnosticTracker

TEST_GREETING = "Hello sir. I'm Adam, your personal AI assistant. What shall we work on today?"
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"


class CancellationToken:
    """Thread-safe cancellation token for speech and model generation."""
    def __init__(self):
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled


class WindowsSAPIVoiceEngine:
    """Native Windows Speech Synthesizer using SAPI5."""
    _voice_instance = None
    _lock = threading.Lock()

    @classmethod
    def get_voice(cls):
        if cls._voice_instance is None:
            with cls._lock:
                if cls._voice_instance is None:
                    cls._voice_instance = win32com.client.Dispatch("SAPI.SpVoice")
        return cls._voice_instance

    @classmethod
    def list_installed_voices(cls) -> list:
        try:
            v = cls.get_voice()
            count = v.GetVoices().Count
            return [v.GetVoices().Item(i).GetDescription() for i in range(count)]
        except Exception:
            return ["Microsoft David Desktop", "Microsoft Zira Desktop"]

    @classmethod
    def speak(cls, text: str, async_mode: bool = False, cancel_token: Optional[CancellationToken] = None):
        """Speaks text using Windows SAPI. Flags: 1 = SVSFlagsAsync, 3 = SVSFPurgeBeforeSpeak | SVSFlagsAsync."""
        try:
            v = cls.get_voice()
            flags = 1 if async_mode else 0
            if cancel_token and cancel_token.is_cancelled:
                return
            v.Speak(text, flags)
        except Exception as e:
            print(f"[WindowsSAPI] Error speaking: {e}")

    @classmethod
    def stop(cls):
        """Instantly purges and cancels any ongoing SAPI speech."""
        try:
            v = cls.get_voice()
            # Flag 3 = SVSFPurgeBeforeSpeak | SVSFlagsAsync (clears active buffer immediately)
            v.Speak("", 3)
        except Exception:
            pass


class ElevenLabsVoiceEngine:
    """ElevenLabs Voice Integration for Alexander Kensington."""

    @classmethod
    async def verify_voice_access(cls) -> Tuple[bool, Dict[str, Any]]:
        api_key = Settings.get_elevenlabs_api_key()
        if not api_key:
            return False, {
                "error": "MISSING_KEY",
                "message": "ElevenLabs API key is not configured in .env."
            }

        voice_id = Settings.ELEVENLABS_VOICE_ID
        url = f"{ELEVENLABS_BASE_URL}/voices/{voice_id}"
        headers = {"xi-api-key": api_key, "Accept": "application/json"}

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    return True, {
                        "status": "ready",
                        "voice_name": data.get("name", "Alexander Kensington"),
                        "voice_id": voice_id,
                        "message": f"Successfully verified access to voice: {data.get('name', voice_id)}"
                    }
                elif resp.status_code == 401:
                    return False, {"error": "INVALID_KEY", "message": "ElevenLabs API key is invalid."}
                elif resp.status_code == 402:
                    return False, {"error": "PAYMENT_REQUIRED", "message": "Free users cannot use library voices via API."}
                elif resp.status_code == 429:
                    return False, {"error": "QUOTA_EXHAUSTED", "message": "ElevenLabs quota exhausted."}
                else:
                    return False, {"error": "API_ERROR", "message": f"ElevenLabs returned HTTP {resp.status_code}."}
        except Exception as e:
            from adam.security import sanitize_error_message
            return False, {"error": "NETWORK_ERROR", "message": sanitize_error_message(e, service_name="ElevenLabs")}

    @classmethod
    async def stream_speech(
        cls,
        text: str,
        turn_id: str,
        cancel_token: Optional[CancellationToken] = None,
        chunk_size: int = 4096
    ) -> AsyncGenerator[bytes, None]:
        api_key = Settings.get_elevenlabs_api_key()
        if not api_key:
            raise ValueError("ElevenLabs API key not configured in .env.")

        voice_id = Settings.ELEVENLABS_VOICE_ID
        model_id = Settings.ELEVENLABS_MODEL_ID
        url = f"{ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}/stream"
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg"
        }
        payload = {
            "text": text,
            "model_id": model_id,
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code == 402:
                    raise RuntimeError("ElevenLabs HTTP 402: Free users cannot use library voices via API.")
                if response.status_code != 200:
                    await response.aread()
                    raise RuntimeError(f"ElevenLabs stream error (HTTP {response.status_code}).")

                async for chunk in response.aiter_bytes(chunk_size=chunk_size):
                    if cancel_token and cancel_token.is_cancelled:
                        break
                    if chunk:
                        yield chunk

    @classmethod
    async def synthesize_test_greeting(cls) -> Tuple[bool, bytes, str]:
        audio_buffer = bytearray()
        try:
            async for chunk in cls.stream_speech(TEST_GREETING, turn_id="isolated_test"):
                audio_buffer.extend(chunk)
            return True, bytes(audio_buffer), "Greeting synthesized successfully."
        except Exception as e:
            return False, b"", str(e)


class EdgeTTSVoiceEngine:
    """
    Microsoft Azure Neural TTS Integration via edge-tts.
    Provides ultra-natural, expressive, warm ChatGPT/Jarvis-quality conversational speech.
    Completely free, zero API key required, with instant pygame.mixer playback and cancellation.
    """
    _pygame_initialized = False
    _mixer_output_device_id: Optional[str] = None
    _mixer_output_device_name: str = "Default System Output"
    _playback_lock = threading.Lock()

    CANDIDATE_VOICES = {
        "guy": {
            "name": "en-US-GuyNeural",
            "label": "Option 1: Guy (Natural, conversational American English - ChatGPT feel)",
            "friendly": "Guy Neural (US English)",
            "cloud_hosted": True,
            "provider": "Microsoft Edge Neural Service (Free, zero API key, encrypted HTTPS/WSS)"
        },
        "ryan": {
            "name": "en-GB-RyanNeural",
            "label": "Option 2: Ryan (Cultured, articulate British English - Jarvis feel)",
            "friendly": "Ryan Neural (UK English)",
            "cloud_hosted": True,
            "provider": "Microsoft Edge Neural Service (Free, zero API key, encrypted HTTPS/WSS)"
        },
        "christopher": {
            "name": "en-US-ChristopherNeural",
            "label": "Option 3: Christopher (Clear, engaging American English)",
            "friendly": "Christopher Neural (US English)",
            "cloud_hosted": True,
            "provider": "Microsoft Edge Neural Service (Free, zero API key, encrypted HTTPS/WSS)"
        }
    }

    @classmethod
    def _get_current_output_endpoint(cls) -> Tuple[Optional[str], str]:
        """Returns (endpoint_id, friendly_name) for the current Windows default playback device."""
        try:
            from adam.audio import get_default_output_endpoint
            ep = get_default_output_endpoint()
            if ep.get("available"):
                return ep.get("id"), ep.get("name") or "Default System Output"
        except Exception:
            pass
        return None, "Default System Output"

    @classmethod
    def _reset_mixer(cls) -> None:
        """Safely shuts down pygame.mixer so the next speak re-opens on the current Windows default output."""
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.quit()
        except Exception:
            pass
        cls._pygame_initialized = False
        cls._mixer_output_device_id = None

    @classmethod
    def _ensure_mixer(cls, force_reinit: bool = False):
        cur_id, cur_name = cls._get_current_output_endpoint()
        device_changed = (
            cls._pygame_initialized
            and cur_id is not None
            and cls._mixer_output_device_id is not None
            and cur_id != cls._mixer_output_device_id
        )
        if not cls._pygame_initialized or force_reinit or device_changed:
            prev_name = cls._mixer_output_device_name
            try:
                os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
                import pygame
                if cls._pygame_initialized or device_changed or force_reinit:
                    try:
                        if pygame.mixer.get_init():
                            pygame.mixer.quit()
                    except Exception:
                        pass
                pygame.mixer.init()
                cls._pygame_initialized = True
                cls._mixer_output_device_id = cur_id
                cls._mixer_output_device_name = cur_name
                if device_changed or force_reinit:
                    DiagnosticTracker.get_instance().record_event(
                        "PLAYBACK_DEVICE_SWITCHED",
                        f"Switched audio playback from '{prev_name}' to '{cur_name}'.",
                    )
            except Exception as e:
                cls._pygame_initialized = False
                cls._mixer_output_device_id = None
                print(f"[EdgeTTS] Pygame mixer init error: {e}")
                raise

    @classmethod
    async def synthesize_audio(cls, text: str, voice_name: str) -> bytes:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice_name)
        audio_buffer = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.extend(chunk["data"])
        return bytes(audio_buffer)

    @classmethod
    def speak(cls, text: str, voice_name: Optional[str] = None, async_mode: bool = False, cancel_token: Optional[CancellationToken] = None):
        import io
        if not voice_name:
            Settings.reload()
            voice_name = Settings.EDGE_TTS_VOICE

        def _worker():
            with cls._playback_lock:
                if cancel_token and cancel_token.is_cancelled:
                    return
                try:
                    cls._ensure_mixer()
                    import pygame
                    loop = asyncio.new_event_loop()
                    raw_audio = loop.run_until_complete(cls.synthesize_audio(text, voice_name))
                    loop.close()

                    if not raw_audio or (cancel_token and cancel_token.is_cancelled):
                        return

                    sound_io = io.BytesIO(raw_audio)
                    pygame.mixer.music.load(sound_io)
                    pygame.mixer.music.play()

                    while pygame.mixer.music.get_busy():
                        if cancel_token and cancel_token.is_cancelled:
                            pygame.mixer.music.stop()
                            break
                        time.sleep(0.04)
                except Exception as e:
                    cls._reset_mixer()
                    DiagnosticTracker.get_instance().record_event(
                        "PLAYBACK_ERROR",
                        f"EdgeTTS playback error ({type(e).__name__}); mixer reset for next output device.",
                    )
                    print(f"[EdgeTTS] Playback error: {e}. Falling back to Windows SAPI.")
                    WindowsSAPIVoiceEngine.speak(text, async_mode=False, cancel_token=cancel_token)

        if async_mode:
            threading.Thread(target=_worker, daemon=True).start()
        else:
            _worker()

    @classmethod
    def stop(cls):
        try:
            import pygame
            if pygame.mixer.get_init():
                pygame.mixer.music.stop()
        except Exception:
            pass


class UnifiedVoiceManager:
    """Coordinates active TTS output across Edge-TTS, ElevenLabs, and Windows SAPI."""
    _active_provider = "auto"
    _fallback_active = False

    SAMPLE_LINES = [
        "Good morning, sir. What shall we work on?",
        "I found the file, sir. Would you like me to open it?"
    ]

    @classmethod
    def get_active_provider(cls) -> str:
        if cls._active_provider and cls._active_provider != "auto":
            if cls._active_provider in ("windows_tts", "windows_sapi"):
                return "windows_tts"
            if cls._active_provider == "elevenlabs" and not cls._fallback_active:
                return "elevenlabs"
            if cls._active_provider == "edge_tts":
                return "edge_tts"

        Settings.reload()
        env_pref = os.getenv("ACTIVE_TTS_PROVIDER", "edge_tts").lower()
        if env_pref in ("windows_tts", "windows_sapi"):
            return "windows_tts"
        if env_pref == "elevenlabs" and not cls._fallback_active:
            return "elevenlabs"
        if env_pref == "edge_tts":
            return "edge_tts"
        if cls._fallback_active:
            return "windows_tts"
        return "edge_tts"

    @classmethod
    def set_active_provider(cls, provider: str, voice_name: Optional[str] = None):
        cls._active_provider = provider.lower()
        if cls._active_provider in ("windows_tts", "windows_sapi"):
            cls._fallback_active = True
        elif cls._active_provider == "edge_tts":
            cls._fallback_active = False
            if voice_name:
                Settings.EDGE_TTS_VOICE = voice_name
        else:
            cls._fallback_active = False

    @classmethod
    def get_active_voice_description(cls) -> str:
        provider = cls.get_active_provider()
        Settings.reload()
        if provider == "edge_tts":
            voice = Settings.EDGE_TTS_VOICE
            label = "Natural Neural Voice"
            for k, info in EdgeTTSVoiceEngine.CANDIDATE_VOICES.items():
                if info["name"] == voice:
                    label = info["friendly"]
                    break
            return f"Microsoft Edge Neural ({label}) [ChatGPT-level natural warmth, free & zero API key]"
        elif provider == "windows_tts":
            return "Windows SAPI (Microsoft David Desktop) [Local offline fallback]"
        elif provider == "elevenlabs":
            return "Alexander Kensington – Studio Quality (ElevenLabs Voice ID: mZ8K1MPRiT5wDQaasg3i)"
        else:
            return f"Edge Neural Voice ({Settings.EDGE_TTS_VOICE})"

    @classmethod
    def speak(cls, text: str, async_mode: bool = False, cancel_token: Optional[CancellationToken] = None):
        """
        Speaks text through the active voice engine.
        Priority:
        1. ElevenLabs (if explicitly configured and not HTTP 402)
        2. Edge Neural TTS (default natural expressive voice)
        3. Windows SAPI (offline fallback)
        """
        from adam.tools import clean_text_for_speech
        cleaned_text = clean_text_for_speech(text)
        if not cleaned_text:
            return

        provider = cls.get_active_provider()
        DiagnosticTracker.get_instance().record_event(
            "QUEUED_FOR_SPEECH",
            f"Queued for {provider}: \"{cleaned_text}\"",
            spoken_text=cleaned_text
        )

        # 1. Edge-TTS Neural Voice (ChatGPT feel, zero billing, natural warmth)
        if provider == "edge_tts":
            try:
                EdgeTTSVoiceEngine.speak(cleaned_text, voice_name=Settings.EDGE_TTS_VOICE, async_mode=async_mode, cancel_token=cancel_token)
                return
            except Exception as e:
                print(f"[Voice] Edge-TTS error ({e}), routing to Windows SAPI fallback.")
                WindowsSAPIVoiceEngine.speak(cleaned_text, async_mode=async_mode, cancel_token=cancel_token)
                return

        # 2. Explicit Windows SAPI
        if provider == "windows_tts" or cls._fallback_active:
            WindowsSAPIVoiceEngine.speak(cleaned_text, async_mode=async_mode, cancel_token=cancel_token)
            return

        # 3. ElevenLabs if active
        if provider == "elevenlabs" and Settings.get_elevenlabs_api_key():
            def _elevenlabs_worker():
                import io
                try:
                    loop = asyncio.new_event_loop()
                    async def _try_elevenlabs():
                        chunks = []
                        async for chunk in ElevenLabsVoiceEngine.stream_speech(cleaned_text, turn_id="bg", cancel_token=cancel_token):
                            chunks.append(chunk)
                        return b"".join(chunks)

                    try:
                        audio_data = loop.run_until_complete(_try_elevenlabs())
                    finally:
                        loop.close()

                    if audio_data and not (cancel_token and cancel_token.is_cancelled):
                        with EdgeTTSVoiceEngine._playback_lock:
                            try:
                                EdgeTTSVoiceEngine._ensure_mixer()
                                import pygame
                                sound_io = io.BytesIO(audio_data)
                                pygame.mixer.music.load(sound_io)
                                pygame.mixer.music.play()
                                while pygame.mixer.music.get_busy():
                                    if cancel_token and cancel_token.is_cancelled:
                                        pygame.mixer.music.stop()
                                        break
                                    time.sleep(0.04)
                            except Exception as play_err:
                                EdgeTTSVoiceEngine._reset_mixer()
                                DiagnosticTracker.get_instance().record_event(
                                    "PLAYBACK_ERROR",
                                    f"ElevenLabs playback error ({type(play_err).__name__}); mixer reset.",
                                )
                                raise
                        return
                    if not audio_data:
                        raise RuntimeError("ElevenLabs returned empty audio.")
                except Exception as e:
                    err_str = str(e)
                    if "402" in err_str or "payment_required" in err_str:
                        cls._fallback_active = True
                        print("[Voice] ElevenLabs 402 encountered. Falling back to Edge-TTS neural voice.")
                    try:
                        EdgeTTSVoiceEngine.speak(cleaned_text, async_mode=False, cancel_token=cancel_token)
                    except Exception:
                        WindowsSAPIVoiceEngine.speak(cleaned_text, async_mode=False, cancel_token=cancel_token)

            if async_mode:
                threading.Thread(target=_elevenlabs_worker, daemon=True).start()
            else:
                _elevenlabs_worker()
            return

        # Default fallback
        EdgeTTSVoiceEngine.speak(cleaned_text, async_mode=async_mode, cancel_token=cancel_token)

    @classmethod
    def stop(cls):
        """Immediately halts speech playback across all engines."""
        EdgeTTSVoiceEngine.stop()
        WindowsSAPIVoiceEngine.stop()

    @classmethod
    def play_sample(cls, voice_key: str, sample_idx: int = 0) -> str:
        """Plays one of the required test lines for a candidate voice."""
        key = voice_key.lower().strip()
        voice_info = EdgeTTSVoiceEngine.CANDIDATE_VOICES.get(key)
        if not voice_info:
            # Default to guy
            voice_info = EdgeTTSVoiceEngine.CANDIDATE_VOICES["guy"]
            key = "guy"

        idx = max(0, min(sample_idx, len(cls.SAMPLE_LINES) - 1))
        text = cls.SAMPLE_LINES[idx]
        print(f"[Voice Sample] Playing '{text}' using {voice_info['name']} ({voice_info['friendly']})...")
        EdgeTTSVoiceEngine.speak(text, voice_name=voice_info["name"], async_mode=False)
        return f"Played sample line {idx+1} with {voice_info['friendly']}."

