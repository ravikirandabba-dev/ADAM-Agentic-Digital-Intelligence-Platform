"""
Multi-Step Reasoning & Task Planning Engine for ADAM (Phase 4B).

Strictly separated from model routing, desktop tools, and permissions:
- Breaks compound user requests into structured, numbered ExecutionPlans.
- Maps every executable step strictly to an existing registered ToolRegistry tool.
- Never bypasses ToolRegistry.execute(), permissions, confirmations, validation,
  timeouts, cancellation, or desktop isolation.
- Enforces prerequisite dependencies (skips downstream steps if prerequisites fail).
- Prevents duplicate execution and never blindly retries side-effecting actions.
- Supports safe recovery/resume and cancellation of partially completed plans.
- Produces concise, natural spoken updates addressing the user as 'sir'.
"""

from dataclasses import dataclass, field
from enum import Enum
import json
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid

from adam.integrations.results import ToolResult, ToolStatus
from adam.tools import APP_MAP, normalize_command_text


class PlanStepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    AWAITING_CONFIRMATION = "awaiting_confirmation"


@dataclass
class PlanStep:
    step_id: int
    description: str
    tool_name: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[int] = field(default_factory=list)
    requires_confirmation: bool = False
    status: PlanStepStatus = PlanStepStatus.PENDING
    result_summary: str = ""
    result_data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    recoverable: bool = False
    attempts: int = 0
    needs_synthesis: bool = False
    unsupported_reason: Optional[str] = None
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def fingerprint(self) -> str:
        if not self.tool_name:
            return ""
        canonical = json.dumps(self.arguments, sort_keys=True, ensure_ascii=True)
        return f"{self.tool_name}::{canonical}"


@dataclass
class ExecutionPlan:
    plan_id: str
    goal: str
    steps: List[PlanStep] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    cancelled: bool = False
    missing_info_question: Optional[str] = None
    needs_model_synthesis: bool = False
    synthesis_prompt_hint: str = ""

    def get_step(self, step_id: int) -> Optional[PlanStep]:
        for s in self.steps:
            if s.step_id == step_id:
                return s
        return None

    def summary_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {st.value: 0 for st in PlanStepStatus}
        for s in self.steps:
            counts[s.status.value] += 1
        return counts

    def has_paused_or_pending(self) -> bool:
        return any(
            s.status in (PlanStepStatus.PENDING, PlanStepStatus.AWAITING_CONFIRMATION)
            for s in self.steps
        )

    def has_awaiting_confirmation(self) -> Optional[PlanStep]:
        for s in self.steps:
            if s.status == PlanStepStatus.AWAITING_CONFIRMATION:
                return s
        return None

    def to_compact_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "goal": self.goal,
            "cancelled": self.cancelled,
            "steps": [
                {
                    "id": s.step_id,
                    "description": s.description,
                    "tool": s.tool_name,
                    "depends_on": list(s.depends_on),
                    "status": s.status.value,
                    "summary": s.result_summary,
                }
                for s in self.steps
            ],
        }


@dataclass
class PlanExecutionOutcome:
    plan: ExecutionPlan
    spoken_report: str
    tool_results: List[ToolResult] = field(default_factory=list)
    completed_steps: List[int] = field(default_factory=list)
    failed_steps: List[int] = field(default_factory=list)
    skipped_steps: List[int] = field(default_factory=list)
    cancelled_steps: List[int] = field(default_factory=list)
    awaiting_confirmation_step: Optional[int] = None
    needs_model_synthesis: bool = False


_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:and\s+)?then\s+|\s+and\s+then\s+|\s+then\s+|\s*,\s+and\s+|\s*;\s*|\s+and\s+(?=(?:also\s+)?(?:open|launch|start|run|bring\s+up|close|exit|shut|minimize|maximize|restore|focus|switch|set|turn|mute|unmute|find|search|locate|check|list|read|write|copy|lock|play|pause|next|previous|summarize)\b)|\s*,\s+(?=(?:also\s+)?(?:open|launch|start|run|bring\s+up|close|exit|shut|minimize|maximize|restore|focus|switch|set|turn|mute|unmute|find|search|locate|check|list|read|write|copy|lock|play|pause|next|previous|summarize)\b))",
    re.IGNORECASE,
)

_EXT_MAP: Dict[str, str] = {
    "pdf": ".pdf",
    "pdfs": ".pdf",
    "text": ".txt",
    "txt": ".txt",
    "markdown": ".md",
    "md": ".md",
    "python": ".py",  # Note: validated against SAFE_FILE_EXTENSIONS by search_files
    "py": ".py",
    "word": ".docx",
    "doc": ".doc",
    "docx": ".docx",
    "excel": ".xlsx",
    "xlsx": ".xlsx",
    "csv": ".csv",
    "json": ".json",
    "image": ".png",
    "png": ".png",
    "jpg": ".jpg",
    "jpeg": ".jpeg",
}

_FOLDER_ALIASES = ("downloads", "documents", "desktop", "adam")

_SENSITIVE_WINDOW_CLOSE_RE = re.compile(r"^(?:close|exit|shut)\s+(?:the\s+|my\s+)?(.+)$", re.IGNORECASE)
_WINDOW_VERB_RE = re.compile(r"^(minimize|maximize|restore|focus|switch\s+to)\s+(?:the\s+|my\s+)?(.+)$", re.IGNORECASE)
_OPEN_FOLDER_RE = re.compile(r"^open\s+(?:the\s+|my\s+)?folder\s+(.+)$|^open\s+(?:the\s+|my\s+)?(downloads|documents|desktop|adam)(?:\s+folder)?$", re.IGNORECASE)
_OPEN_URL_RE = re.compile(r"^open\s+(https?://\S+)$", re.IGNORECASE)
_OPEN_APP_RE = re.compile(r"^(?:open|launch|start|bring\s+up)\s+(?:the\s+|my\s+)?(.+?)(?:\s+for\s+me|\s+please)?$", re.IGNORECASE)
_SET_VOLUME_RE = re.compile(r"^(?:set|turn)\s+(?:my\s+|the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$|^volume\s+(\d{1,3})\s*(?:%|percent)?$", re.IGNORECASE)
_MUTE_RE = re.compile(r"^(mute|unmute)(?:\s+(?:the\s+|my\s+)?(?:audio|volume|sound))?$", re.IGNORECASE)
_FIND_FILES_RE = re.compile(
    r"^(?:find|search(?:\s+for)?|locate|list)\s+(?:the\s+|my\s+|all\s+)?(?:(latest|newest|most\s+recent)\s+)?(?:(\w+)\s+)?files?(?:\s+in\s+(?:the\s+|my\s+)?(downloads|documents|desktop|adam|project)(?:\s+folder)?)?$",
    re.IGNORECASE,
)
_FIND_LATEST_TYPE_RE = re.compile(
    r"^(?:find|search(?:\s+for)?|locate)\s+(?:the\s+|my\s+)?(latest|newest|most\s+recent)\s+(\w+)(?:\s+file)?(?:\s+in\s+(?:the\s+|my\s+)?(downloads|documents|desktop|adam|project)(?:\s+folder)?)?$",
    re.IGNORECASE,
)
_BATTERY_DISK_RE = re.compile(r"\b(?:battery|disk|storage)\b", re.IGNORECASE)
_SYSTEM_STATUS_RE = re.compile(r"\b(?:system\s+status|cpu|ram|memory\s+usage)\b", re.IGNORECASE)
_LIST_WINDOWS_RE = re.compile(r"^(?:list|show)\s+(?:open\s+)?windows$|^what\s+windows\s+are\s+open\??$", re.IGNORECASE)
_LOCK_RE = re.compile(r"^lock\s+(?:my\s+|the\s+)?(?:workstation|laptop|pc|computer|screen)$", re.IGNORECASE)
_MEDIA_RE = re.compile(r"^(play\s*/\s*pause|play|pause|next(?:\s+track|\s+song)?|previous(?:\s+track|\s+song)?)$", re.IGNORECASE)
_RUN_TESTS_RE = re.compile(r"^run\s+(?:its|the|my|project)?\s*tests?$", re.IGNORECASE)
_SUMMARIZE_RE = re.compile(r"^summarize\b", re.IGNORECASE)
_MISSING_VOL_RE = re.compile(r"^(?:set|turn)\s+(?:my\s+|the\s+)?volume$|^volume$", re.IGNORECASE)
_MISSING_OPEN_RE = re.compile(r"^(?:open|launch|start)$|^open\s+(?:the\s+|my\s+)?folder$", re.IGNORECASE)

_PLAN_CANCEL_RE = re.compile(r"^(?:cancel|abort|stop)\s+(?:the\s+|that\s+|my\s+)?plan$", re.IGNORECASE)
_PLAN_RESUME_RE = re.compile(
    r"^(?:resume|continue)(?:\s+(?:the\s+|that\s+|my\s+)?plan)?$|^confirm(?:\s+(?:it|that|step|and\s+continue))?$|^yes[,\s]+(?:confirm|proceed|continue)$",
    re.IGNORECASE,
)

# Extensions safely accepted by search_files (matches adam/tools.py SAFE_FILE_EXTENSIONS)
_SAFE_SEARCH_EXTENSIONS = frozenset({
    ".txt", ".md", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".csv",
    ".ppt", ".pptx", ".rtf", ".odt", ".ods", ".json", ".yaml", ".yml",
    ".xml", ".log", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
    ".svg", ".mp3", ".wav", ".flac", ".mp4", ".mkv", ".mov",
})


class TaskPlanner:
    """
    Creates, tracks, executes (strictly through ToolRegistry), pauses,
    resumes, and cancels bounded multi-step execution plans.
    """

    def __init__(
        self,
        *,
        max_steps: int = 6,
        plan_ttl_seconds: float = 300.0,
        max_readonly_retries: int = 1,
        time_fn=time.monotonic,
    ):
        self._max_steps = max(1, int(max_steps))
        self._plan_ttl_seconds = max(30.0, float(plan_ttl_seconds))
        self._max_readonly_retries = max(0, min(2, int(max_readonly_retries)))
        self._time = time_fn
        self._lock = threading.RLock()
        self._active_plan: Optional[ExecutionPlan] = None
        self._recent_plans: List[ExecutionPlan] = []

    # ------------------------------------------------------------------
    # Active plan lifecycle
    # ------------------------------------------------------------------

    def get_active_plan(self) -> Optional[ExecutionPlan]:
        now = self._time()
        with self._lock:
            if self._active_plan is None:
                return None
            if (now - self._active_plan.updated_at) > self._plan_ttl_seconds:
                self._active_plan = None
                return None
            return self._active_plan

    def set_active_plan(self, plan: Optional[ExecutionPlan]) -> None:
        with self._lock:
            if plan is not None:
                plan.updated_at = self._time()
                self._recent_plans.append(plan)
                if len(self._recent_plans) > 3:
                    self._recent_plans = self._recent_plans[-3:]
            self._active_plan = plan

    def is_plan_cancel_command(self, text: str) -> bool:
        cleaned = normalize_command_text(text).strip()
        return bool(_PLAN_CANCEL_RE.match(cleaned)) and self.get_active_plan() is not None

    def is_plan_resume_command(self, text: str) -> bool:
        cleaned = normalize_command_text(text).strip()
        plan = self.get_active_plan()
        if plan is None or not plan.has_paused_or_pending():
            return False
        return bool(_PLAN_RESUME_RE.match(cleaned))

    def cancel_active_plan(self) -> Tuple[bool, str]:
        with self._lock:
            plan = self.get_active_plan()
            if plan is None:
                return False, "There isn't an active plan to cancel, sir."
            plan.cancelled = True
            cancelled_count = 0
            for step in plan.steps:
                if step.status in (PlanStepStatus.PENDING, PlanStepStatus.AWAITING_CONFIRMATION):
                    step.status = PlanStepStatus.CANCELLED
                    cancelled_count += 1
            plan.updated_at = self._time()
            self._active_plan = None
            return True, f"I've cancelled the remaining {cancelled_count} step{'s' if cancelled_count != 1 else ''}, sir."

    # ------------------------------------------------------------------
    # Plan construction (compact, deterministic, Ollama-budget friendly)
    # ------------------------------------------------------------------

    @staticmethod
    def _split_clauses(text: str) -> Tuple[List[str], List[bool]]:
        """
        Splits a compound command into clauses and records whether each clause
        explicitly depends on the preceding clause ('then' / 'and then').
        """
        cleaned = normalize_command_text(text).strip().rstrip(".")
        if not cleaned:
            return [], []

        clauses: List[str] = []
        seq_flags: List[bool] = []
        last_end = 0
        next_is_seq = False

        for m in _CLAUSE_SPLIT_RE.finditer(cleaned):
            part = cleaned[last_end : m.start()].strip(" ,;")
            if part:
                clauses.append(part)
                seq_flags.append(next_is_seq)
            sep = m.group(0).lower()
            next_is_seq = "then" in sep
            last_end = m.end()

        tail = cleaned[last_end:].strip(" ,;")
        if tail:
            clauses.append(tail)
            seq_flags.append(next_is_seq)

        return clauses, seq_flags

    def build_plan(self, user_text: str, registry: Any) -> Optional[ExecutionPlan]:
        """
        Builds a bounded ExecutionPlan mapped to existing ToolRegistry tools.
        Returns None when the request does not match structured planning clauses
        (caller should fall back to ModelRouter.run_with_tools()).
        """
        clauses, seq_flags = self._split_clauses(user_text)
        if not clauses:
            return None

        plan = ExecutionPlan(
            plan_id=uuid.uuid4().hex[:8],
            goal=normalize_command_text(user_text).strip(),
            created_at=self._time(),
            updated_at=self._time(),
        )

        last_folder_alias: Optional[str] = None
        last_app_name: Optional[str] = None
        last_search_step_id: Optional[int] = None
        seen_fingerprints: Set[str] = set()
        recognized_any_tool = False

        for idx, clause in enumerate(clauses):
            if len(plan.steps) >= self._max_steps:
                break
            c_clean = re.sub(r"^also\s+", "", clause.strip(), flags=re.IGNORECASE).strip()
            c_lower = c_clean.lower()
            explicit_seq = seq_flags[idx] if idx < len(seq_flags) else False
            prev_step_id = plan.steps[-1].step_id if plan.steps else None

            # Check missing-information cases first (never guess parameters!)
            if _MISSING_VOL_RE.match(c_lower):
                plan.missing_info_question = "What volume percentage would you like me to set, sir?"
                return plan
            if _MISSING_OPEN_RE.match(c_lower):
                plan.missing_info_question = "Which app or approved folder would you like me to open, sir?"
                return plan

            step = self._clause_to_step(
                step_id=len(plan.steps) + 1,
                clause=c_clean,
                registry=registry,
                last_folder_alias=last_folder_alias,
                last_app_name=last_app_name,
                last_search_step_id=last_search_step_id,
                explicit_seq=explicit_seq,
                prev_step_id=prev_step_id,
            )
            if step is None:
                continue

            # Deduplicate identical executable tool steps within one plan
            fp = step.fingerprint()
            if fp and fp in seen_fingerprints:
                continue
            if fp:
                seen_fingerprints.add(fp)

            if step.tool_name:
                recognized_any_tool = True
                if step.tool_name == "open_folder":
                    last_folder_alias = str(step.arguments.get("folder") or "")
                elif step.tool_name == "launch_app":
                    last_app_name = str(step.arguments.get("app_name") or "")
                elif step.tool_name == "search_files":
                    last_search_step_id = step.step_id
            if step.needs_synthesis:
                plan.needs_model_synthesis = True
                plan.synthesis_prompt_hint = c_clean

            plan.steps.append(step)

        has_unsupported = any(s.unsupported_reason for s in plan.steps)
        if not recognized_any_tool and not has_unsupported and not plan.missing_info_question:
            return None
        return plan

    def _clause_to_step(
        self,
        *,
        step_id: int,
        clause: str,
        registry: Any,
        last_folder_alias: Optional[str],
        last_app_name: Optional[str],
        last_search_step_id: Optional[int],
        explicit_seq: bool,
        prev_step_id: Optional[int],
    ) -> Optional[PlanStep]:
        lower = clause.lower().strip()
        deps: List[int] = [prev_step_id] if (explicit_seq and prev_step_id is not None) else []

        def _spec_requires_confirm(tool_name: str, args: Dict[str, Any]) -> bool:
            spec = registry.get(tool_name) if registry is not None else None
            if spec is not None and getattr(spec, "requires_confirmation", False):
                return True
            if tool_name == "lock_workstation":
                return True
            if tool_name == "window_control" and str(args.get("action", "")).lower() == "close":
                return True
            return False

        def _make_step(desc: str, tool_name: str, args: Dict[str, Any], extra_deps: Optional[List[int]] = None) -> Optional[PlanStep]:
            if registry is not None and registry.get(tool_name) is None:
                return None
            all_deps = list(dict.fromkeys(deps + (extra_deps or [])))
            return PlanStep(
                step_id=step_id,
                description=desc,
                tool_name=tool_name,
                arguments=args,
                depends_on=all_deps,
                requires_confirmation=_spec_requires_confirm(tool_name, args),
            )

        # 1. Open approved folder
        m_folder = _OPEN_FOLDER_RE.match(lower)
        if m_folder:
            folder = (m_folder.group(1) or m_folder.group(2) or "").strip().lower()
            folder = re.sub(r"\s+folder$", "", folder).strip()
            if folder in _FOLDER_ALIASES:
                return _make_step(f"Open {folder.capitalize()} folder", "open_folder", {"folder": folder})
            return None

        # 2. Open URL
        m_url = _OPEN_URL_RE.match(clause)
        if m_url:
            url = m_url.group(1).strip()
            return _make_step(f"Open {url}", "open_url", {"url": url})

        # 3. Search / find latest files (read-only metadata search)
        m_latest = _FIND_LATEST_TYPE_RE.match(lower)
        m_files = _FIND_FILES_RE.match(lower)
        if m_latest or m_files:
            m = m_latest or m_files
            is_latest = bool(m.group(1))
            raw_type = (m.group(2) or "").strip().lower()
            raw_folder = (m.group(3) or "").strip().lower()
            folder_alias = (
                "adam" if raw_folder == "project"
                else raw_folder if raw_folder in _FOLDER_ALIASES
                else (last_folder_alias if last_folder_alias in _FOLDER_ALIASES else "all")
            )
            args: Dict[str, Any] = {
                "folder": folder_alias,
                "sort_by": "modified_desc" if is_latest else "name",
                "limit": 1 if is_latest else 5,
            }
            if raw_type in _EXT_MAP:
                ext = _EXT_MAP[raw_type]
                if ext in _SAFE_SEARCH_EXTENSIONS:
                    args["extension"] = ext
                else:
                    # Unsafe/non-allowlisted extension like .py -> report honestly as unsupported
                    return PlanStep(
                        step_id=step_id,
                        description=f"Search for {raw_type} files",
                        tool_name=None,
                        depends_on=list(deps),
                        unsupported_reason=(
                            f"Searching '{ext}' files isn't enabled by the safe file-extension allowlist."
                        ),
                    )
            elif raw_type and raw_type not in ("all", "my", "the", "a", "any"):
                args["query"] = raw_type

            extra_dep = []
            if raw_folder == "" and last_folder_alias and prev_step_id is not None:
                extra_dep.append(prev_step_id)
            return _make_step(f"Find files in {folder_alias}", "search_files", args, extra_deps=extra_dep)

        # 4. Volume & mute
        m_vol = _SET_VOLUME_RE.match(lower)
        if m_vol:
            pct = int(m_vol.group(1) or m_vol.group(2))
            if 0 <= pct <= 100:
                return _make_step(f"Set volume to {pct}%", "set_volume", {"percent": pct})
            return None

        m_mute = _MUTE_RE.match(lower)
        if m_mute:
            is_mute = m_mute.group(1).lower() == "mute"
            return _make_step("Mute audio" if is_mute else "Unmute audio", "mute_audio", {"mute": is_mute})

        # 5. Media controls
        m_media = _MEDIA_RE.match(lower)
        if m_media:
            token = m_media.group(1).lower()
            action = "next" if token.startswith("next") else "previous" if token.startswith("previous") else "play_pause"
            return _make_step(f"Media {action.replace('_', ' ')}", "media_control", {"action": action})

        # 6. Workstation lock (always confirmation-gated!)
        if _LOCK_RE.match(lower):
            return _make_step("Lock workstation", "lock_workstation", {})

        # 7. Window management
        m_close = _SENSITIVE_WINDOW_CLOSE_RE.match(lower)
        if m_close:
            target = m_close.group(1).strip()
            if target in ("it", "that", "this") and last_app_name:
                target = last_app_name
            return _make_step(f"Close {target}", "window_control", {"target": target, "action": "close"})

        m_win = _WINDOW_VERB_RE.match(lower)
        if m_win:
            verb = "switch" if m_win.group(1).lower().startswith("switch") else m_win.group(1).lower()
            target = m_win.group(2).strip()
            if target in ("it", "that", "this") and last_app_name:
                target = last_app_name
            return _make_step(f"{verb.capitalize()} {target}", "window_control", {"target": target, "action": verb})

        if _LIST_WINDOWS_RE.match(lower):
            return _make_step("List open windows", "list_windows", {})

        # 8. System / battery / disk status
        if _BATTERY_DISK_RE.search(lower):
            return _make_step("Check battery and disk status", "get_battery_and_disk_status", {})
        if _SYSTEM_STATUS_RE.search(lower):
            return _make_step("Check system status", "get_system_status", {})

        # 9. Allowlisted application launch (and safe 'open my ADAM project' -> open_folder)
        m_open = _OPEN_APP_RE.match(lower)
        if m_open:
            raw_tgt = m_open.group(1).strip()
            if raw_tgt in ("adam project", "adam folder", "my adam project"):
                return _make_step("Open ADAM project folder", "open_folder", {"folder": "adam"})
            if raw_tgt in APP_MAP:
                return _make_step(f"Open {raw_tgt}", "launch_app", {"app_name": raw_tgt})

        # 10. Unsupported command-execution step (e.g. "run its tests") — never fabricate or execute shell!
        if _RUN_TESTS_RE.match(lower):
            return PlanStep(
                step_id=step_id,
                description="Run project tests",
                tool_name=None,
                depends_on=list(deps),
                unsupported_reason="I don't have an approved test-runner tool to execute arbitrary shell commands, sir.",
            )

        # 11. Model synthesis step (e.g. "summarize their purpose")
        if _SUMMARIZE_RE.match(lower):
            extra_dep = (
                [last_search_step_id]
                if last_search_step_id is not None
                else ([prev_step_id] if prev_step_id is not None else [])
            )
            return PlanStep(
                step_id=step_id,
                description="Summarize results",
                tool_name=None,
                depends_on=list(dict.fromkeys(deps + extra_dep)),
                needs_synthesis=True,
            )

        return None

    # ------------------------------------------------------------------
    # Safe sequential execution strictly through ToolRegistry
    # ------------------------------------------------------------------

    async def execute_plan(
        self,
        plan: ExecutionPlan,
        registry: Any,
        *,
        cancel_token: Optional[Any] = None,
        confirmed_step_ids: Optional[Set[int]] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> PlanExecutionOutcome:
        """
        Executes plan steps sequentially through ToolRegistry.execute().
        Preserves already-completed steps so paused/interrupted plans can safely resume.
        """
        confirmed_ids = set(confirmed_step_ids or set())
        tool_results: List[ToolResult] = []
        completed_steps: List[int] = []
        failed_steps: List[int] = []
        skipped_steps: List[int] = []
        cancelled_steps: List[int] = []
        executed_fingerprints: Set[str] = {
            s.fingerprint() for s in plan.steps if s.status == PlanStepStatus.COMPLETED and s.fingerprint()
        }
        awaiting_step_id: Optional[int] = None

        self.set_active_plan(plan)

        for step in plan.steps:
            # Already completed on a previous run -> preserve state and never duplicate!
            if step.status == PlanStepStatus.COMPLETED:
                completed_steps.append(step.step_id)
                continue
            if step.status in (PlanStepStatus.SKIPPED, PlanStepStatus.CANCELLED):
                if step.status == PlanStepStatus.SKIPPED:
                    skipped_steps.append(step.step_id)
                else:
                    cancelled_steps.append(step.step_id)
                continue

            # Cancellation check before every step
            if plan.cancelled or (cancel_token is not None and getattr(cancel_token, "is_cancelled", False)):
                plan.cancelled = True
                step.status = PlanStepStatus.CANCELLED
                cancelled_steps.append(step.step_id)
                continue

            # Prerequisite check: never run a step when a dependency has not COMPLETED
            prereqs_ok = True
            failed_dep_id: Optional[int] = None
            for dep_id in step.depends_on:
                dep_step = plan.get_step(dep_id)
                if dep_step is None or dep_step.status != PlanStepStatus.COMPLETED:
                    prereqs_ok = False
                    failed_dep_id = dep_id
                    break
            if not prereqs_ok:
                step.status = PlanStepStatus.SKIPPED
                step.result_summary = f"Skipped because step {failed_dep_id} did not complete."
                skipped_steps.append(step.step_id)
                continue

            # Non-tool synthesis step is handed off to ModelRouter by caller after tool steps finish
            if step.needs_synthesis:
                step.status = PlanStepStatus.COMPLETED
                step.result_summary = "Ready to summarize gathered results."
                completed_steps.append(step.step_id)
                continue

            # Unsupported step (e.g. arbitrary shell command / disallowed file extension)
            if step.tool_name is None:
                step.status = PlanStepStatus.FAILED
                step.error = step.unsupported_reason or "No approved tool is available for this step."
                step.result_summary = step.error
                failed_steps.append(step.step_id)
                continue

            # Duplicate fingerprint guard inside the same plan
            fp = step.fingerprint()
            if fp and fp in executed_fingerprints:
                step.status = PlanStepStatus.SKIPPED
                step.result_summary = "Skipped duplicate step."
                skipped_steps.append(step.step_id)
                continue

            # Confirmation gate (never bypass sensitive/destructive actions!)
            is_confirmed = step.step_id in confirmed_ids
            if step.requires_confirmation and not is_confirmed:
                step.status = PlanStepStatus.AWAITING_CONFIRMATION
                step.result_summary = f"Step {step.step_id} ({step.description}) needs your confirmation first, sir."
                awaiting_step_id = step.step_id
                plan.updated_at = self._time()
                # Pause remaining steps cleanly without marking them failed or running them
                break

            # Determine read-only recoverability from ToolSpec (never blindly retry side effects!)
            spec = registry.get(step.tool_name)
            is_read_only = bool(spec is not None and getattr(spec, "read_only", False))
            max_attempts = (1 + self._max_readonly_retries) if is_read_only else 1

            step.status = PlanStepStatus.RUNNING
            step.started_at = self._time()
            result: Optional[ToolResult] = None

            for attempt in range(1, max_attempts + 1):
                step.attempts = attempt
                if on_progress and attempt == 1:
                    on_progress(f"Working on step {step.step_id}: {step.description}.")

                result = await registry.execute(
                    step.tool_name,
                    step.arguments,
                    confirmed=is_confirmed,
                    cancel_token=cancel_token,
                )

                if result.status == ToolStatus.SUCCESS:
                    break
                if result.status == ToolStatus.CANCELLED:
                    break
                if result.status in (ToolStatus.CONFIRMATION_REQUIRED, ToolStatus.DENIED, ToolStatus.LOCKED, ToolStatus.UNAVAILABLE):
                    break
                # Only retry recoverable read-only timeouts/errors
                if is_read_only and attempt < max_attempts and result.status in (ToolStatus.TIMEOUT, ToolStatus.ERROR):
                    step.recoverable = True
                    continue
                break

            step.finished_at = self._time()
            plan.updated_at = step.finished_at

            if result is None:
                step.status = PlanStepStatus.FAILED
                step.error = "No tool result returned."
                step.result_summary = step.error
                failed_steps.append(step.step_id)
                continue

            tool_results.append(result)
            step.result_summary = result.spoken_summary
            step.result_data = dict(result.data or {})

            if result.status == ToolStatus.SUCCESS:
                step.status = PlanStepStatus.COMPLETED
                completed_steps.append(step.step_id)
                if fp:
                    executed_fingerprints.add(fp)
            elif result.status == ToolStatus.CANCELLED:
                plan.cancelled = True
                step.status = PlanStepStatus.CANCELLED
                cancelled_steps.append(step.step_id)
            elif result.status == ToolStatus.CONFIRMATION_REQUIRED:
                step.status = PlanStepStatus.AWAITING_CONFIRMATION
                awaiting_step_id = step.step_id
                break
            else:
                step.status = PlanStepStatus.FAILED
                step.error = result.error or result.spoken_summary
                failed_steps.append(step.step_id)

        # Clear active plan if nothing remains paused/pending
        if awaiting_step_id is None and not plan.has_paused_or_pending():
            self.set_active_plan(None)
        else:
            plan.updated_at = self._time()

        spoken = self.build_spoken_report(
            plan,
            completed_steps=completed_steps,
            failed_steps=failed_steps,
            skipped_steps=skipped_steps,
            cancelled_steps=cancelled_steps,
            awaiting_step_id=awaiting_step_id,
        )

        return PlanExecutionOutcome(
            plan=plan,
            spoken_report=spoken,
            tool_results=tool_results,
            completed_steps=completed_steps,
            failed_steps=failed_steps,
            skipped_steps=skipped_steps,
            cancelled_steps=cancelled_steps,
            awaiting_confirmation_step=awaiting_step_id,
            needs_model_synthesis=bool(plan.needs_model_synthesis and completed_steps and awaiting_step_id is None and not plan.cancelled),
        )

    async def resume_active_plan(
        self,
        registry: Any,
        *,
        confirm_paused_step: bool = False,
        cancel_token: Optional[Any] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> Optional[PlanExecutionOutcome]:
        """Resumes the active paused/pending plan while preserving already-completed steps."""
        plan = self.get_active_plan()
        if plan is None:
            return None
        confirmed_ids: Set[int] = set()
        paused = plan.has_awaiting_confirmation()
        if paused is not None and confirm_paused_step:
            confirmed_ids.add(paused.step_id)
        elif paused is not None and not confirm_paused_step:
            # Stay paused honestly until explicitly confirmed
            return PlanExecutionOutcome(
                plan=plan,
                spoken_report=f"Step {paused.step_id} ({paused.description}) is still waiting for your confirmation, sir. Say 'confirm' to continue or 'cancel plan' to stop.",
                awaiting_confirmation_step=paused.step_id,
            )
        return await self.execute_plan(
            plan,
            registry,
            cancel_token=cancel_token,
            confirmed_step_ids=confirmed_ids,
            on_progress=on_progress,
        )

    @staticmethod
    def build_spoken_report(
        plan: ExecutionPlan,
        *,
        completed_steps: List[int],
        failed_steps: List[int],
        skipped_steps: List[int],
        cancelled_steps: List[int],
        awaiting_step_id: Optional[int],
    ) -> str:
        """
        Produces a short, natural spoken update (never dumps raw JSON or long technical plans).
        Always reports honestly which steps succeeded, failed, paused, or were skipped.
        """
        if awaiting_step_id is not None:
            paused = plan.get_step(awaiting_step_id)
            desc = paused.description if paused else f"step {awaiting_step_id}"
            prefix = (
                f"I finished {len(completed_steps)} step{'s' if len(completed_steps) != 1 else ''}, sir. "
                if completed_steps
                else ""
            )
            return f"{prefix}{desc} needs your confirmation first. Say 'confirm' to continue or 'cancel plan' to stop."

        if cancelled_steps:
            done_part = (
                f"I completed {len(completed_steps)} step{'s' if len(completed_steps) != 1 else ''} before cancelling"
                if completed_steps
                else "I cancelled the plan before running any steps"
            )
            return f"{done_part}, sir."

        if completed_steps and not failed_steps and not skipped_steps:
            summaries = [
                plan.get_step(sid).result_summary
                for sid in completed_steps
                if plan.get_step(sid) and plan.get_step(sid).result_summary and not plan.get_step(sid).needs_synthesis
            ]
            if len(summaries) == 1:
                return summaries[0]
            if len(summaries) == 2:
                return f"{summaries[0]} {summaries[1]}"
            return f"All {len(completed_steps)} steps are done, sir."

        parts: List[str] = []
        if completed_steps:
            done_labels = [plan.get_step(sid).description for sid in completed_steps if plan.get_step(sid)]
            parts.append(f"I completed {', '.join(done_labels)}")
        if failed_steps:
            fail_details = []
            for sid in failed_steps:
                st = plan.get_step(sid)
                if st:
                    reason = st.error or st.result_summary or "it didn't succeed"
                    fail_details.append(f"{st.description} ({reason})")
            parts.append(f"couldn't finish {', '.join(fail_details)}")
        if skipped_steps:
            parts.append(
                f"skipped {len(skipped_steps)} dependent step{'s' if len(skipped_steps) != 1 else ''}"
            )
        if not parts:
            return "I couldn't complete that plan, sir."
        joined = "; ".join(parts)
        return f"{joined}, sir." if "sir" not in joined.lower() else joined
