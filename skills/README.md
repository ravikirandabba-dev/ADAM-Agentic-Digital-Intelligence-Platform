# ADAM Skills System

The ADAM skills system enables modular, repeatable, and testable extensions to Adam's capabilities.

## Architecture

Each skill resides in its own subdirectory under `skills/<skill_name>/` and consists of three components:

1. **`skill.json` (Manifest)**: Machine-readable declaration of the skill, including:
   - `name`: Human-readable name.
   - `id`: Unique identifier (matches directory name).
   - `version`: Semantic version.
   - `description`: Summary of what the skill does.
   - `parameters`: JSON Schema describing expected inputs.
   - `entry_point`: Python function or handler path (e.g. `handler:execute`).
   - `triggers`: Keyphrases or intents that suggest this skill.

2. **`handler.py` (Implementation)**: Executable Python code defining the action. Must expose:
   ```python
   async def execute(params: dict, context: dict) -> dict:
       ...
       return {"success": True, "result": ...}
   ```

3. **`SKILL.md` (Documentation)**: Human and model guidance on when to invoke the skill, expected behavior, and constraints.

## Loading and Execution Flow

1. At startup, the `SkillRegistry` scans `skills/*/skill.json`.
2. Validates schema and registers the handler.
3. Exposes registered skills to Adam's conversation model as callable tools and directly via API endpoints (`/api/skills/list`, `/api/skills/run`).
4. Every skill execution enforces parameter validation and safe execution timeouts.
