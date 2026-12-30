"""
Dynamic Skills Engine for ADAM.
Discovers, validates, and invokes modular skills from the skills/ directory.
"""

import json
import importlib.util
from pathlib import Path
from typing import Dict, Any, List, Optional

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


class Skill:
    def __init__(self, skill_dir: Path, manifest: Dict[str, Any]):
        self.skill_dir = skill_dir
        self.manifest = manifest
        self.id = manifest.get("id", skill_dir.name)
        self.name = manifest.get("name", self.id)
        self.description = manifest.get("description", "")
        self.version = manifest.get("version", "1.0.0")
        self.parameters = manifest.get("parameters", {})
        self.triggers = manifest.get("triggers", [])
        self.entry_point = manifest.get("entry_point", "handler:execute")
        self._handler_callable = None

    def load_handler(self):
        """Dynamically imports the skill's entry point."""
        if self._handler_callable is not None:
            return self._handler_callable

        module_name, func_name = self.entry_point.split(":")
        handler_file = self.skill_dir / f"{module_name}.py"

        if not handler_file.exists():
            raise FileNotFoundError(f"Skill '{self.id}' missing entry point file: {handler_file}")

        spec = importlib.util.spec_from_file_location(f"adam_skills_{self.id}", handler_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module spec for {handler_file}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if not hasattr(module, func_name):
            raise AttributeError(f"Module {handler_file.name} does not expose function '{func_name}'")

        self._handler_callable = getattr(module, func_name)
        return self._handler_callable

    async def execute(self, params: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Executes the skill handler with error catching."""
        handler = self.load_handler()
        try:
            res = await handler(params, context or {})
            return res
        except Exception as e:
            return {
                "success": False,
                "error": f"Error executing skill '{self.id}': {str(e)}",
                "spoken_summary": f"I ran into an issue executing the {self.name} skill, sir."
            }


class SkillsRegistry:
    _skills: Dict[str, Skill] = {}

    @classmethod
    def discover_skills(cls) -> Dict[str, Skill]:
        """Discovers all valid skills in skills/ directory."""
        cls._skills.clear()
        if not SKILLS_DIR.exists():
            return cls._skills

        for item in SKILLS_DIR.iterdir():
            if item.is_dir():
                manifest_path = item / "skill.json"
                if manifest_path.exists():
                    try:
                        data = json.loads(manifest_path.read_text(encoding="utf-8"))
                        skill = Skill(skill_dir=item, manifest=data)
                        cls._skills[skill.id] = skill
                    except Exception as err:
                        print(f"[SkillsRegistry] Error loading skill from {item}: {err}")

        return cls._skills

    @classmethod
    def list_skills(cls) -> List[Dict[str, Any]]:
        if not cls._skills:
            cls.discover_skills()
        return [
            {
                "id": s.id,
                "name": s.name,
                "version": s.version,
                "description": s.description,
                "triggers": s.triggers,
                "parameters": s.parameters,
            }
            for s in cls._skills.values()
        ]

    @classmethod
    def get_skill(cls, skill_id: str) -> Optional[Skill]:
        if not cls._skills:
            cls.discover_skills()
        return cls._skills.get(skill_id)

    @classmethod
    async def run_skill(cls, skill_id: str, params: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        skill = cls.get_skill(skill_id)
        if not skill:
            return {
                "success": False,
                "error": f"Skill '{skill_id}' not found.",
                "spoken_summary": f"I couldn't find a skill named {skill_id}, sir."
            }
        return await skill.execute(params, context)

    @classmethod
    def get_manifests_summary(cls) -> str:
        """Formatted string for inclusion in LLM prompt."""
        skills = cls.list_skills()
        if not skills:
            return "No skills currently registered."
        lines = []
        for s in skills:
            lines.append(f"- Skill '{s['id']}': {s['name']} - {s['description']}")
            lines.append(f"  Triggers: {', '.join(s['triggers'])}")
            lines.append(f"  Parameters: {json.dumps(s['parameters'])}")
        return "\n".join(lines)
