"""
Tool Specification Base Model for ADAM's Unified Tool Registry.
Exports Pydantic argument schemas cleanly to native Gemini FunctionDeclaration objects.
"""

import re
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Type
from pydantic import BaseModel, ConfigDict, Field, field_validator

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_.\-]{0,63}$")


def _clean_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simplifies Pydantic JSON Schema slightly for maximum compatibility with
    Gemini FunctionDeclaration parameters_json_schema.
    """
    cleaned: Dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title":
            continue
        if isinstance(value, dict):
            cleaned[key] = _clean_json_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [
                _clean_json_schema(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


class EmptyToolArgs(BaseModel):
    """Parameter schema for zero-argument tools (rejects unexpected keys)."""
    model_config = ConfigDict(extra="forbid")


class ToolSpec(BaseModel):
    """Definition of a single callable tool registered in ToolRegistry."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1)
    connector_id: str = "local_desktop"
    args_model: Type[BaseModel] = EmptyToolArgs
    permission_grant: str = "none"
    requires_confirmation: bool = False
    respect_workstation_lock: bool = True
    read_only: bool = False
    risk_level: Literal["low", "medium", "high"] = "low"
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    untrusted_output: bool = False
    handler: Callable[..., Any]
    availability_check: Optional[Callable[[], Tuple[bool, str]]] = None

    @field_validator("name")
    @classmethod
    def _validate_tool_name(cls, value: str) -> str:
        if not _TOOL_NAME_RE.match(value):
            raise ValueError(
                f"Invalid tool name '{value}'. Must start with a letter/underscore and contain only letters, digits, '_', '.', or '-' (max 64 chars)."
            )
        return value

    def json_schema(self) -> Dict[str, Any]:
        return _clean_json_schema(self.args_model.model_json_schema())

    def to_gemini_declaration(self):
        """Builds a native google.genai.types.FunctionDeclaration."""
        from google.genai import types

        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self.json_schema(),
        )

    def to_ollama_tool(self) -> Dict[str, Any]:
        """
        Exports this tool specification in Ollama/OpenAI-compatible function-tool format.
        Reuses self.json_schema() so schema constraints stay single-sourced.
        Returns a fresh serializable dictionary without internal permission metadata.
        """
        import copy

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.json_schema()),
            },
        }
