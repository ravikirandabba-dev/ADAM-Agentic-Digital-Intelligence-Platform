"""
ADAM Main Entry Point.
Starts the FastAPI backend and desktop interface for Ravi Kiran.
"""

import sys
import uvicorn
from adam.config import Settings
from adam.skills_engine import SkillsRegistry
from adam.identity import IdentityManager


def main():
    print("=" * 60)
    print("         ADAM - Personal AI Assistant for Ravi Kiran")
    print("=" * 60)
    print(f"Timezone:  {Settings.USER_TIMEZONE}")
    print(f"Voice ID:  {Settings.ELEVENLABS_VOICE_ID} (Alexander Kensington)")
    
    # Check voice readiness
    voice_ready, voice_msg = Settings.check_voice_readiness()
    if voice_ready:
        print("[Voice]    ElevenLabs configuration ready.")
    else:
        print(f"[Voice]    Note: {voice_msg}")

    # Discover and list registered skills
    skills = SkillsRegistry.discover_skills()
    print(f"[Skills]   Loaded {len(skills)} skill(s): {', '.join(skills.keys())}")

    # Verify ADAM.md identity load
    adam_doc = IdentityManager.get_adam_instructions()
    print(f"[Identity] ADAM.md loaded successfully ({len(adam_doc)} chars).")

    host = Settings.ADAM_HOST
    port = Settings.ADAM_PORT
    print(f"[Server]   Starting assistant at http://{host}:{port}")
    print("=" * 60)

    uvicorn.run("adam.server:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
