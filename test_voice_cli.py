"""
Isolated ElevenLabs Voice Test CLI for ADAM.
Verifies access to Alexander Kensington voice ID (mZ8K1MPRiT5wDQaasg3i)
and tests the exact greeting:
"Hello Ravi. I’m Adam, your personal AI assistant. What shall we work on today?"

Run with: .venv\\Scripts\\python test_voice_cli.py
"""

import sys
import asyncio
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from adam.config import Settings
from adam.voice import ElevenLabsVoiceEngine, TEST_GREETING


async def run_voice_test():
    print("=" * 65)
    print("       ADAM Isolated Voice Test (Alexander Kensington)")
    print("=" * 65)
    print(f"Target Voice ID: {Settings.ELEVENLABS_VOICE_ID}")
    print(f"Speech Model:    {Settings.ELEVENLABS_MODEL_ID}")
    print(f"Test Greeting:   \"{TEST_GREETING}\"")
    print("-" * 65)

    # 1. Check if key is configured
    key = Settings.get_elevenlabs_api_key()
    if not key:
        print("\n[RESULT] FAILED - Missing API Key")
        print("ElevenLabs API key is not configured in .env.")
        print("Please edit C:\\ADAM\\.env and set:")
        print("  ELEVENLABS_API_KEY=your_actual_key_here")
        print("  ELEVENLABS_VOICE_ID=mZ8K1MPRiT5wDQaasg3i")
        return False

    print("\n[Step 1/2] Verifying voice credentials and permissions...")
    success, details = await ElevenLabsVoiceEngine.verify_voice_access()

    if not success:
        print(f"\n[RESULT] Verification Failed: {details.get('error', 'UNKNOWN')}")
        print(f"Details: {details.get('message', 'No details available.')}")
        return False

    print(f"SUCCESS: {details.get('message')}")
    print(f"Voice Name: {details.get('voice_name')} (ID: {details.get('voice_id')})")

    # 2. Synthesize isolated greeting audio
    print("\n[Step 2/2] Synthesizing Alexander's greeting audio stream...")
    syn_success, audio_bytes, syn_msg = await ElevenLabsVoiceEngine.synthesize_test_greeting()

    if not syn_success:
        print(f"\n[RESULT] Audio Synthesis Failed: {syn_msg}")
        return False

    output_path = Path(__file__).parent / "alexander_greeting.mp3"
    output_path.write_bytes(audio_bytes)
    print(f"SUCCESS: Generated {len(audio_bytes):,} bytes of audio.")
    print(f"Saved greeting audio to: {output_path.resolve()}")
    print("\nAlexander Kensington greeting test PASSED.")
    return True


if __name__ == "__main__":
    asyncio.run(run_voice_test())
