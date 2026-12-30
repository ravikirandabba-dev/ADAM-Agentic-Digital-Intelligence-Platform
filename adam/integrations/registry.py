"""
Central Unified Tool Registry for ADAM.
Single source of truth for:
- Tool registration with Pydantic schemas and permission requirements.
- Dynamic connector & tool availability / health reporting.
- Unified SkillsRegistry integration (e.g., daily_planner).
- Native Gemini FunctionDeclaration export (only available tools).
- Safe execution with central permission enforcement, validation, timeouts,
  cancellation, and redacted diagnostic logging.
"""

import asyncio
import inspect
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field, ValidationError, create_model, field_validator

from adam.config import Settings
from adam.diagnostics import DiagnosticTracker
import psutil
from adam.integrations.auth import get_connector_auth_summary
from adam.integrations.base import EmptyToolArgs, ToolSpec
from adam.integrations.permissions import authorize_tool
from adam.integrations.results import ToolResult, ToolStatus
from adam.permissions import PermissionsManager
from adam.security import sanitize_error_message
from adam.skills_engine import Skill, SkillsRegistry
from adam.tools import (
    APP_MAP,
    DesktopTools,
    FindFileArgs,
    LaunchAppArgs,
    MediaControlArgs,
    MuteAudioArgs,
    OpenFolderArgs,
    OpenUrlArgs,
    SearchFilesArgs,
    SetVolumeArgs,
    WindowControlArgs,
    WriteClipboardArgs,
    is_workstation_locked,
)


class _StrictFindFileArgs(FindFileArgs):
    """Reuses FindFileArgs from adam.tools and adds schema-level path-traversal validation."""

    @field_validator("query")
    @classmethod
    def _reject_path_chars(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")
        if ".." in cleaned or "/" in cleaned or "\\" in cleaned or ":" in cleaned:
            raise ValueError("Query must be a simple filename keyword without path characters.")
        return cleaned


_SUPPORTED_SKILL_TYPES: Dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _json_type_to_python(schema_type: str) -> Any:
    key = str(schema_type).lower().strip()
    if key not in _SUPPORTED_SKILL_TYPES:
        raise ValueError(f"Unsupported skill parameter type '{schema_type}'.")
    return _SUPPORTED_SKILL_TYPES[key]


def _build_args_model_from_skill(skill: Skill) -> Type[BaseModel]:
    """Dynamically constructs a Pydantic validation model from a skill.json schema."""
    params = skill.parameters or {}
    properties = params.get("properties", {}) if isinstance(params, dict) else {}
    required = set(params.get("required", [])) if isinstance(params, dict) else set()

    fields: Dict[str, Any] = {}
    for prop_name, prop_meta in properties.items():
        if not isinstance(prop_meta, dict):
            continue
        py_type = _json_type_to_python(prop_meta.get("type", "string"))
        desc = str(prop_meta.get("description", ""))
        if prop_name in required:
            fields[prop_name] = (py_type, Field(..., description=desc))
        else:
            default_val = prop_meta.get("default", None)
            fields[prop_name] = (Optional[py_type], Field(default=default_val, description=desc))

    if not fields:
        return EmptyToolArgs
    model_name = f"SkillArgs_{skill.id}"
    return create_model(model_name, **fields)


class ToolRegistry:
    """Central registry enforcing schemas, availability, permissions, and timeouts."""

    def __init__(self):
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec, *, allow_override: bool = False) -> None:
        if spec.name in self._tools and not allow_override:
            raise ValueError(
                f"Tool '{spec.name}' is already registered. Duplicate registrations are rejected unless allow_override=True."
            )
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def check_availability(self, spec: ToolSpec) -> Tuple[bool, str]:
        """Checks whether a tool's connector and custom availability check are ready."""
        connectors = PermissionsManager.get_connectors()
        if spec.connector_id in connectors:
            status = str(connectors[spec.connector_id].get("status", "not_implemented"))
            if status != "connected":
                return False, f"The {spec.connector_id.replace('_', ' ')} integration isn't connected yet, sir (status: {status})."
        elif spec.connector_id not in ("skills", "system"):
            return False, f"The {spec.connector_id.replace('_', ' ')} integration isn't configured, sir."

        if spec.availability_check is not None:
            try:
                ok, reason = spec.availability_check()
                if not ok:
                    return False, reason
            except Exception:
                return False, f"Tool '{spec.name}' is currently unavailable, sir."

        return True, ""

    def list_tools(self, *, only_available: bool = False) -> List[ToolSpec]:
        result: List[ToolSpec] = []
        for spec in self._tools.values():
            if only_available:
                avail, _ = self.check_availability(spec)
                if not avail:
                    continue
            result.append(spec)
        return result

    def get_connector_health(self) -> Dict[str, Dict[str, Any]]:
        """Dynamic health/status summary across connectors and registered tools."""
        summary = get_connector_auth_summary()
        for cid, info in summary.items():
            matching = [t for t in self._tools.values() if t.connector_id == cid]
            info["registered_tools"] = [t.name for t in matching]
            info["callable_tools"] = [
                t.name for t in matching if self.check_availability(t)[0]
            ]

        skill_tools = [t for t in self._tools.values() if t.connector_id == "skills"]
        if skill_tools:
            summary["skills"] = {
                "name": "Local Skills Engine",
                "status": "connected",
                "verified": True,
                "description": "Registered local modular skills",
                "ready_for_calls": True,
                "registered_tools": [t.name for t in skill_tools],
                "callable_tools": [t.name for t in skill_tools if self.check_availability(t)[0]],
            }
        return summary

    def get_gemini_tools(self) -> List[Any]:
        """Exports only currently available tools as Gemini native Tool declarations."""
        from google.genai import types

        declarations = [spec.to_gemini_declaration() for spec in self.list_tools(only_available=True)]
        if not declarations:
            return []
        return [types.Tool(function_declarations=declarations)]

    def get_ollama_tools(self) -> List[Dict[str, Any]]:
        """Exports only currently available tools in Ollama/OpenAI-compatible format."""
        return [spec.to_ollama_tool() for spec in self.list_tools(only_available=True)]

    async def execute(
        self,
        name: str,
        raw_args: Optional[Dict[str, Any]] = None,
        *,
        confirmed: bool = False,
        cancel_token: Optional[Any] = None,
    ) -> ToolResult:
        """
        Executes a registered tool safely:
        lookup -> availability -> cancellation -> permission/confirmation -> Pydantic validation -> bounded timeout.
        """
        start = time.monotonic()
        spec = self.get(name)
        if spec is None:
            return ToolResult.fail(
                name,
                f"I don't have a tool named '{name}', sir.",
                f"Unknown tool: {name}",
                status=ToolStatus.ERROR,
            )

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            return ToolResult.cancelled(name)

        avail, avail_reason = self.check_availability(spec)
        if not avail:
            DiagnosticTracker.get_instance().record_event(
                "TOOL_UNAVAILABLE",
                f"Tool '{name}' unavailable",
                action_route=f"ToolRegistry ({name})",
            )
            return ToolResult.unavailable(name, avail_reason)

        allowed, auth_status, auth_msg = authorize_tool(
            tool_name=spec.name,
            permission_grant=spec.permission_grant,
            requires_confirmation=spec.requires_confirmation,
            confirmed=confirmed,
            respect_workstation_lock=spec.respect_workstation_lock,
        )
        if not allowed:
            DiagnosticTracker.get_instance().record_event(
                "ACTION_BLOCKED",
                f"Tool '{name}' blocked ({auth_status.value})",
                action_route=f"ToolRegistry ({name})",
            )
            return ToolResult.fail(name, auth_msg, auth_msg, status=auth_status)

        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return ToolResult.fail(name, "The arguments for that tool weren't valid, sir.", "Arguments must be a dict.")

        try:
            validated = spec.args_model.model_validate(raw_args)
        except ValidationError as exc:
            err_item = exc.errors()[0] if exc.errors() else {}
            loc_parts = [str(p) for p in err_item.get("loc", ())]
            field_label = ".".join(loc_parts) if loc_parts else "arguments"
            err_msg = err_item.get("msg", "invalid argument")
            return ToolResult.fail(
                name,
                f"The value for '{field_label}' in {name.replace('_', ' ')} wasn't valid, sir.",
                f"Validation error on '{field_label}': {err_msg}",
            )

        try:
            if inspect.iscoroutinefunction(spec.handler):
                coro = spec.handler(validated)
            else:
                coro = asyncio.to_thread(spec.handler, validated)

            outcome = await asyncio.wait_for(coro, timeout=spec.timeout_seconds)
            elapsed_ms = (time.monotonic() - start) * 1000.0

            if isinstance(outcome, ToolResult):
                outcome.duration_ms = round(elapsed_ms, 1)
                result = outcome
            elif isinstance(outcome, tuple) and len(outcome) == 2:
                ok, msg = bool(outcome[0]), str(outcome[1])
                result = (
                    ToolResult.ok(name, msg, {"message": msg}, untrusted=spec.untrusted_output, duration_ms=elapsed_ms)
                    if ok
                    else ToolResult.fail(name, msg, msg, duration_ms=elapsed_ms)
                )
            elif isinstance(outcome, dict):
                ok = bool(outcome.get("success", True))
                msg = str(outcome.get("spoken_summary") or outcome.get("message") or ("Done, sir." if ok else "That didn't succeed, sir."))
                result = (
                    ToolResult.ok(name, msg, outcome, untrusted=spec.untrusted_output, duration_ms=elapsed_ms)
                    if ok
                    else ToolResult.fail(name, msg, str(outcome.get("error") or msg), duration_ms=elapsed_ms)
                )
            else:
                result = ToolResult.ok(name, str(outcome), {"result": str(outcome)}, untrusted=spec.untrusted_output, duration_ms=elapsed_ms)

            DiagnosticTracker.get_instance().record_event(
                "TOOL_EXECUTED",
                f"Tool '{name}' -> {result.status.value} ({result.duration_ms:.0f}ms)",
                action_route=f"ToolRegistry ({name})",
                result=result.spoken_summary,
            )
            return result

        except asyncio.TimeoutError:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            DiagnosticTracker.get_instance().record_event(
                "TOOL_TIMEOUT",
                f"Tool '{name}' timed out after {spec.timeout_seconds}s",
                action_route=f"ToolRegistry ({name})",
            )
            return ToolResult.timeout(name, spec.timeout_seconds, duration_ms=elapsed_ms)

        except asyncio.CancelledError:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            return ToolResult.cancelled(name, duration_ms=elapsed_ms)

        except Exception as e:
            elapsed_ms = (time.monotonic() - start) * 1000.0
            safe_err = sanitize_error_message(e, fallback="I ran into a problem running that tool, sir.")
            DiagnosticTracker.get_instance().record_event(
                "TOOL_ERROR",
                f"Tool '{name}' raised an error",
                action_route=f"ToolRegistry ({name})",
                result=safe_err,
            )
            return ToolResult.fail(name, safe_err, safe_err, duration_ms=elapsed_ms)


def _register_skills(registry: ToolRegistry) -> None:
    """Integrates discovered SkillsRegistry skills directly into ToolRegistry."""
    skills = SkillsRegistry.discover_skills()
    for skill in skills.values():
        try:
            args_model = _build_args_model_from_skill(skill)
        except ValueError as err:
            DiagnosticTracker.get_instance().record_event(
                "SKILL_SKIPPED",
                f"Skipped skill '{skill.id}' due to invalid schema: {err}",
                action_route="SkillsRegistry",
            )
            continue

        def _make_handler(skill_id: str):
            async def _skill_handler(validated_args: BaseModel):
                params = validated_args.model_dump(exclude_none=True)
                return await SkillsRegistry.run_skill(skill_id, params)
            return _skill_handler

        # Honor optional manifest permission/confirmation hints while preserving safe defaults.
        manifest_grant = str(skill.manifest.get("permission_grant", "none")).strip() or "none"
        manifest_confirm = bool(skill.manifest.get("requires_confirmation", False))
        manifest_read_only = bool(skill.manifest.get("read_only", False))

        tool_name = f"skill_{skill.id}"
        if registry.get(tool_name) is not None:
            DiagnosticTracker.get_instance().record_event(
                "SKILL_SKIPPED",
                f"Skipped duplicate skill tool '{tool_name}'.",
                action_route="SkillsRegistry",
            )
            continue

        registry.register(
            ToolSpec(
                name=tool_name,
                description=f"{skill.name}: {skill.description}",
                connector_id="skills",
                args_model=args_model,
                permission_grant=manifest_grant,
                requires_confirmation=manifest_confirm,
                read_only=manifest_read_only,
                risk_level="medium" if manifest_confirm else "low",
                respect_workstation_lock=False,
                timeout_seconds=10.0,
                handler=_make_handler(skill.id),
            )
        )


def build_default_registry() -> ToolRegistry:
    """Builds the default unified ToolRegistry with verified local tools and skills."""
    registry = ToolRegistry()
    allowed_apps_desc = ", ".join(sorted(set(APP_MAP.keys())))

    registry.register(
        ToolSpec(
            name="launch_app",
            description=(
                "Open an approved Windows desktop app or bring its existing window to the front. "
                f"Approved app_name values: {allowed_apps_desc}."
            ),
            connector_id="local_desktop",
            args_model=LaunchAppArgs,
            permission_grant="launch_apps",
            read_only=False,
            risk_level="low",
            timeout_seconds=15.0,
            handler=lambda args: DesktopTools.launch_app(args.app_name),
        )
    )

    registry.register(
        ToolSpec(
            name="set_volume",
            description="Set the Windows master speaker volume level between 0 and 100 percent.",
            connector_id="local_desktop",
            args_model=SetVolumeArgs,
            permission_grant="volume_control",
            read_only=False,
            risk_level="low",
            timeout_seconds=5.0,
            handler=lambda args: DesktopTools.set_volume(args.percent),
        )
    )

    registry.register(
        ToolSpec(
            name="mute_audio",
            description="Mute or unmute Windows master speaker audio.",
            connector_id="local_desktop",
            args_model=MuteAudioArgs,
            permission_grant="volume_control",
            read_only=False,
            risk_level="low",
            timeout_seconds=5.0,
            handler=lambda args: DesktopTools.mute_volume(args.mute),
        )
    )

    registry.register(
        ToolSpec(
            name="search_files",
            description=(
                "Read-only search for files inside approved local folders (downloads, documents, desktop, adam, or all). "
                "Supports filename keyword, safe extension filtering (e.g. '.txt'), sorting by newest modification time "
                "('modified_desc') or 'name', and returning metadata/filenames ONLY without opening or reading file contents. "
                "Use this tool whenever the user asks to find, list, locate, or check the most recently modified file without opening it."
            ),
            connector_id="local_desktop",
            args_model=SearchFilesArgs,
            permission_grant="file_search",
            read_only=True,
            risk_level="low",
            timeout_seconds=6.0,
            handler=lambda args: DesktopTools.search_files(
                folder=args.folder,
                query=args.query,
                extension=args.extension,
                sort_by=args.sort_by,
                limit=args.limit,
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="find_and_open_file",
            description=(
                "Search approved local folders for a specific known safe document/media file and OPEN it immediately. "
                "Only use this when the user explicitly asks to open a file; use search_files instead for read-only lookups."
            ),
            connector_id="local_desktop",
            args_model=_StrictFindFileArgs,
            permission_grant="file_search",
            read_only=False,
            risk_level="medium",
            timeout_seconds=6.0,
            handler=lambda args: DesktopTools.find_and_open_file(args.query),
        )
    )

    def _system_status_handler(_args: EmptyToolArgs) -> ToolResult:
        health = registry.get_connector_health()
        connected = [v["name"] for v in health.values() if v.get("ready_for_calls")]
        pending = [v["name"] for v in health.values() if not v.get("ready_for_calls")]

        data: Dict[str, Any] = {
            "timezone": Settings.USER_TIMEZONE,
            "workstation_locked": is_workstation_locked(),
            "connectors": {
                cid: {"name": info["name"], "status": info["status"], "verified": info["verified"]}
                for cid, info in health.items()
            },
        }

        metrics_sentence = ""
        try:
            cpu_pct = round(float(psutil.cpu_percent(interval=0.1)), 1)
            vm = psutil.virtual_memory()
            ram_pct = round(float(vm.percent), 1)
            ram_total_gb = round(float(vm.total) / (1024 ** 3), 2)
            ram_used_gb = round(float(vm.used) / (1024 ** 3), 2)
            ram_avail_gb = round(float(vm.available) / (1024 ** 3), 2)
            data.update({
                "cpu_percent": cpu_pct,
                "ram_percent": ram_pct,
                "ram_used_gb": ram_used_gb,
                "ram_total_gb": ram_total_gb,
                "ram_available_gb": ram_avail_gb,
            })
            metrics_sentence = (
                f"CPU is at {cpu_pct:.1f}%, and RAM is at {ram_pct:.1f}% "
                f"({ram_used_gb:.2f} GB used of {ram_total_gb:.2f} GB, with {ram_avail_gb:.2f} GB available), sir. "
            )
        except Exception:
            data["metrics_error"] = "Unable to read live CPU/RAM metrics."
            metrics_sentence = "I couldn't read live CPU and memory metrics right now, sir. "

        summary = (
            f"{metrics_sentence}"
            f"Connected: {', '.join(connected) or 'none'}. "
            f"Not yet connected: {', '.join(pending) or 'none'}."
        )
        return ToolResult.ok("get_system_status", summary, data)

    registry.register(
        ToolSpec(
            name="get_system_status",
            description=(
                "Check live laptop system status including CPU usage percentage, RAM usage percentage, "
                "RAM used/total/available memory in GB, workstation lock state, and which ADAM integrations are connected."
            ),
            connector_id="local_desktop",
            args_model=EmptyToolArgs,
            permission_grant="none",
            read_only=True,
            risk_level="low",
            respect_workstation_lock=False,
            timeout_seconds=3.0,
            handler=_system_status_handler,
        )
    )

    def _map_status_result(tool_name: str, outcome: Dict[str, Any], *, untrusted: bool = False) -> ToolResult:
        ok = bool(outcome.get("success", False))
        msg = str(outcome.get("spoken_summary") or ("Done, sir." if ok else "That didn't succeed, sir."))
        if ok:
            return ToolResult.ok(tool_name, msg, outcome, untrusted=untrusted)
        raw_status = str(outcome.get("status", "error")).lower()
        status_map = {
            "denied": ToolStatus.DENIED,
            "locked": ToolStatus.LOCKED,
            "confirmation_required": ToolStatus.CONFIRMATION_REQUIRED,
        }
        return ToolResult.fail(
            tool_name,
            msg,
            str(outcome.get("error") or msg),
            status=status_map.get(raw_status, ToolStatus.ERROR),
        )

    registry.register(
        ToolSpec(
            name="open_folder",
            description="Open approved folder (downloads, documents, desktop, adam) in Explorer.",
            connector_id="local_desktop",
            args_model=OpenFolderArgs,
            permission_grant="file_search",
            read_only=False,
            risk_level="low",
            timeout_seconds=8.0,
            handler=lambda args: DesktopTools.open_folder(args.folder),
        )
    )

    registry.register(
        ToolSpec(
            name="list_windows",
            description="List visible or minimized open windows on this desktop.",
            connector_id="local_desktop",
            args_model=EmptyToolArgs,
            permission_grant="window_control",
            read_only=True,
            risk_level="low",
            timeout_seconds=4.0,
            handler=lambda _args: _map_status_result("list_windows", DesktopTools.list_windows()),
        )
    )

    registry.register(
        ToolSpec(
            name="window_control",
            description="Control a window: focus, switch, minimize, maximize, restore, or close (close needs confirm).",
            connector_id="local_desktop",
            args_model=WindowControlArgs,
            permission_grant="window_control",
            read_only=False,
            risk_level="medium",
            timeout_seconds=6.0,
            handler=lambda args: _map_status_result(
                "window_control",
                DesktopTools.window_control(args.target, args.action),
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="read_clipboard",
            description="Read text from clipboard (untrusted, max 4096 chars).",
            connector_id="local_desktop",
            args_model=EmptyToolArgs,
            permission_grant="clipboard_access",
            read_only=True,
            untrusted_output=True,
            risk_level="low",
            timeout_seconds=3.0,
            handler=lambda _args: _map_status_result(
                "read_clipboard",
                DesktopTools.read_clipboard(),
                untrusted=True,
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="write_clipboard",
            description="Copy text to clipboard and verify (max 4096 chars).",
            connector_id="local_desktop",
            args_model=WriteClipboardArgs,
            permission_grant="clipboard_access",
            read_only=False,
            risk_level="low",
            timeout_seconds=3.0,
            handler=lambda args: _map_status_result(
                "write_clipboard",
                DesktopTools.write_clipboard(args.text),
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="get_battery_and_disk_status",
            description="Check battery level, charging state, and system drive disk space.",
            connector_id="local_desktop",
            args_model=EmptyToolArgs,
            permission_grant="none",
            read_only=True,
            risk_level="low",
            respect_workstation_lock=False,
            timeout_seconds=3.0,
            handler=lambda _args: _map_status_result(
                "get_battery_and_disk_status",
                DesktopTools.get_battery_and_disk_status(),
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="media_control",
            description="Send media key: play_pause, next, or previous.",
            connector_id="local_desktop",
            args_model=MediaControlArgs,
            permission_grant="media_control",
            read_only=False,
            risk_level="low",
            timeout_seconds=3.0,
            handler=lambda args: _map_status_result(
                "media_control",
                DesktopTools.media_control(args.action),
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="lock_workstation",
            description="Lock Windows workstation (requires confirm and workstation_control grant).",
            connector_id="local_desktop",
            args_model=EmptyToolArgs,
            permission_grant="workstation_control",
            requires_confirmation=True,
            read_only=False,
            risk_level="medium",
            respect_workstation_lock=False,
            timeout_seconds=4.0,
            handler=lambda _args: _map_status_result(
                "lock_workstation",
                DesktopTools.lock_workstation(),
            ),
        )
    )

    registry.register(
        ToolSpec(
            name="open_url",
            description="Open a validated http or https URL in the default browser.",
            connector_id="local_desktop",
            args_model=OpenUrlArgs,
            permission_grant="open_urls",
            read_only=False,
            risk_level="low",
            timeout_seconds=4.0,
            handler=lambda args: _map_status_result(
                "open_url",
                DesktopTools.open_url(args.url),
            ),
        )
    )

    _register_skills(registry)
    return registry
