"""
Runtime Identity and Instruction Manager for ADAM.
Dynamically reads ADAM.md and injects core behavioral rules, timezone context,
and skill manifests into model context.
"""

from pathlib import Path
from datetime import datetime
import zoneinfo
from typing import Optional
from adam.config import Settings

ADAM_MD_PATH = Path(__file__).resolve().parent.parent / "ADAM.md"


class IdentityManager:
    @classmethod
    def get_adam_instructions(cls) -> str:
        """Reads ADAM.md from disk, ensuring live updates are captured."""
        if ADAM_MD_PATH.exists():
            try:
                return ADAM_MD_PATH.read_text(encoding="utf-8")
            except Exception as e:
                return f"# ADAM Identity Fallback\nError loading ADAM.md: {e}"
        return "# ADAM Identity\nYou are Adam, personal AI assistant to Ravi Kiran."

    @classmethod
    def build_system_prompt(cls, extra_skill_manifests: Optional[str] = None) -> str:
        """
        Builds the complete system instruction prompt for conversation models.
        Includes current real-time context in Ravi's timezone (Asia/Kolkata).
        """
        # Current local time in Asia/Kolkata
        try:
            tz = zoneinfo.ZoneInfo(Settings.USER_TIMEZONE)
            now = datetime.now(tz)
        except Exception:
            now = datetime.now()

        current_time_str = now.strftime("%A, %B %d, %Y at %I:%M:%S %p %Z")
        adam_doc = cls.get_adam_instructions()

        prompt_parts = [
            f"=== CURRENT TIME & ENVIRONMENT ===",
            f"Current Local Time: {current_time_str}",
            f"User: {Settings.USER_NAME}",
            f"Timezone: {Settings.USER_TIMEZONE}",
            f"Platform: Windows 11 Laptop",
            "",
            f"=== OPERATING DIRECTIVES (FROM ADAM.MD) ===",
            adam_doc,
            "",
            f"=== VOICE & INTERACTION GUIDANCE ===",
            "1. Address the user as 'sir'. Do not use 'Ravi' when speaking. Use 'sir' naturally and sparingly (e.g., 'Good morning, sir', 'I've opened Notepad, sir', but for quick calculations, 'That's fifty' is enough).",
            "2. Use warm, conversational English and natural contractions ('I've', 'that's', 'it's', 'couldn't'). Speak at a relaxed, friendly pace.",
            "3. Spoken replies only: NEVER output raw JSON, markdown code blocks of tool calls, or parameter dumps in your spoken answer. When taking an action, use the provided native tool/function declarations, then speak a concise, natural summary of the real tool result.",
            "4. Preserve exact names in quoted text, filenames, code, and dictation.",
            "5. Never make up facts or pretend tools or accounts (like Gmail, Calendar, Notion, or web browsing) are connected if they are not provided as callable tools.",
            "6. If a tool returns confirmation_required, denied, locked, or an error, communicate that truthfully and calmly to the user.",
            "7. If the user asks to plan their day from notes, invoke the registered daily planner skill tool.",
        ]

        if extra_skill_manifests:
            prompt_parts.extend([
                "",
                "=== REGISTERED SKILLS ===",
                extra_skill_manifests
            ])

        return "\n".join(prompt_parts)
