"""
Conversation & Context Management for ADAM (Phase 4A).

Pure, thread-safe conversation layer kept strictly separate from model routing,
desktop tool execution, and permission enforcement:
- Structured multi-turn history with bounded context size (friendly to Ollama 2048 ctx).
- Stale-context pruning so old unrelated topics do not pollute fresh requests.
- Entity & action memory for natural follow-up references ("open it", "close that",
  "do the same again").
- Deterministic intent classification distinguishing greetings/questions, explicit
  desktop commands, follow-up references, multi-step tasks, and ambiguous requests.
- Short clarification state retaining the original task without repeating questions.
- Rapid duplicate-action guard (bypassed only on explicit "do the same again" replay).
"""

from dataclasses import dataclass, field
from enum import Enum
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


class IntentType(str, Enum):
    SLEEP = "sleep"
    CONVERSATIONAL = "conversational"
    DESKTOP_COMMAND = "desktop_command"
    FOLLOWUP_REFERENCE = "followup_reference"
    MULTI_STEP = "multi_step"
    AMBIGUOUS = "ambiguous"


@dataclass
class ConversationTurn:
    role: str
    content: str
    timestamp: float
    route: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_message(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class PendingClarification:
    original_task: str
    question: str
    expected_slot: str
    created_at: float
    asked_count: int = 1


@dataclass
class IntentClassification:
    intent: IntentType
    normalized_text: str
    confidence: str  # "high" | "medium" | "low"
    reason: str
    resolved_command: Optional[str] = None
    clarification_question: Optional[str] = None
    requires_confirmation: bool = False
    is_explicit_replay: bool = False


_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|what'?s\s+up|thanks|thank\s+you)\b",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"(?:\?\s*$|^(?:what|why|how|when|where|who|which|whose|can\s+you\s+explain|tell\s+me\s+about|explain|define|describe|compare|calculate|is|are|was|were|do|does|did|should|would|could)\b)",
    re.IGNORECASE,
)
_SLEEP_RE = re.compile(
    r"^(?:go\s+to\s+sleep|sleep|standby|goodnight|bye)$",
    re.IGNORECASE,
)
_MULTI_STEP_CONN_RE = re.compile(
    r"\b(?:and\s+then|then|and\s+(?:also\s+)?(?:open|launch|start|close|minimize|maximize|restore|set|turn|mute|unmute|find|search|check|read|write|copy|lock|play|pause))\b",
    re.IGNORECASE,
)
_REPLAY_RE = re.compile(
    r"^(?:do\s+(?:the\s+same|that)\s+again|repeat\s+(?:that|last\s+(?:action|command))|try\s+(?:that\s+)?again|run\s+that\s+again|same\s+thing\s+again)$",
    re.IGNORECASE,
)
_OPEN_REF_RE = re.compile(
    r"^(?:open|launch|start|bring\s+up)\s+(?:it|that|this|that\s+one|the\s+same\s+one)$",
    re.IGNORECASE,
)
_CLOSE_REF_RE = re.compile(
    r"^(?:close|exit|shut)\s+(?:it|that|this|that\s+window|that\s+app)$",
    re.IGNORECASE,
)
_WINDOW_REF_RE = re.compile(
    r"^(minimize|maximize|restore)\s+(?:it|that|this|that\s+window)$",
    re.IGNORECASE,
)
_UNDERSPECIFIED_RE = re.compile(
    r"^(open|launch|start|close|find|search|set\s+volume|turn\s+volume|volume|play|mute\s+or\s+unmute|do\s+it|handle\s+it|fix\s+it)$",
    re.IGNORECASE,
)
_EXPLICIT_DESKTOP_HINT_RE = re.compile(
    r"^(?:open|launch|start|run|bring\s+up|find|search(?:\s+for)?|locate|set\s+volume|turn\s+volume|volume|mute|unmute)\b",
    re.IGNORECASE,
)
_FOLDER_EXTRACT_RE = re.compile(
    r"\b(downloads|documents|desktop|adam)\b",
    re.IGNORECASE,
)
_APP_ALIAS_RE = re.compile(
    r"^(?:open|launch|start|run|bring\s+up)\s+(.+?)(?:\s+for\s+me|\s+please)?$",
    re.IGNORECASE,
)
_SHORT_CLEAR_RE = re.compile(r"^[a-z0-9._\- ]{1,48}$", re.IGNORECASE)


def _clean_utterance(text: str) -> str:
    cleaned = str(text or "").strip()
    cleaned = re.sub(
        r"^(?:(?:hey|hi|hello|ok|okay)?\s*adam\s*[,:]?\s*)+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"^(?:can\s+you\s+(?:please\s+)?|could\s+you\s+(?:please\s+)?|please\s+)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned


class ConversationManager:
    """
    Maintains structured multi-turn conversation state, entity references,
    clarification context, and duplicate-action suppression.
    """

    def __init__(
        self,
        *,
        max_turns: int = 16,
        max_context_messages: int = 10,
        max_context_chars: int = 2800,
        stale_after_seconds: float = 300.0,
        clarification_ttl_seconds: float = 90.0,
        duplicate_window_seconds: float = 2.5,
        time_fn=time.monotonic,
    ):
        self._max_turns = max(2, int(max_turns))
        self._max_context_messages = max(2, int(max_context_messages))
        self._max_context_chars = max(40, int(max_context_chars))
        self._stale_after_seconds = max(10.0, float(stale_after_seconds))
        self._clarification_ttl_seconds = max(10.0, float(clarification_ttl_seconds))
        self._duplicate_window_seconds = max(0.0, float(duplicate_window_seconds))
        self._time = time_fn
        self._lock = threading.RLock()

        self._turns: List[ConversationTurn] = []
        self._entities: Dict[str, Tuple[str, float, int]] = {}  # kind -> (value, ts, seq)
        self._entity_seq: int = 0
        self._last_action: Optional[Dict[str, Any]] = None
        self._recent_actions: Dict[str, float] = {}  # fingerprint -> ts
        self._pending_clarification: Optional[PendingClarification] = None

    # ------------------------------------------------------------------
    # Turn & context management
    # ------------------------------------------------------------------

    def record_turn(
        self,
        role: str,
        content: str,
        *,
        route: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        text = str(content or "").strip()
        if not text:
            return
        now = self._time()
        with self._lock:
            self._turns.append(
                ConversationTurn(
                    role=role,
                    content=text,
                    timestamp=now,
                    route=route,
                    metadata=dict(metadata or {}),
                )
            )
            if len(self._turns) > self._max_turns:
                self._turns = self._turns[-self._max_turns :]

    def record_entity(self, kind: str, value: str) -> None:
        clean_kind = str(kind or "").strip().lower()
        clean_val = str(value or "").strip()
        if not clean_kind or not clean_val:
            return
        with self._lock:
            self._entity_seq += 1
            self._entities[clean_kind] = (clean_val, self._time(), self._entity_seq)

    def get_entity(self, kind: str) -> Optional[str]:
        now = self._time()
        with self._lock:
            item = self._entities.get(kind.strip().lower())
            if not item:
                return None
            value, ts, _seq = item
            if (now - ts) > self._stale_after_seconds:
                self._entities.pop(kind.strip().lower(), None)
                return None
            return value

    def record_action(
        self,
        command_text: str,
        *,
        action_name: str,
        target: str = "",
        success: bool = False,
        replayable: bool = True,
        requires_confirmation: bool = False,
    ) -> None:
        now = self._time()
        fp = self._action_fingerprint(action_name, target or command_text)
        with self._lock:
            self._recent_actions[fp] = now
            self._prune_recent_actions(now)
            self._last_action = {
                "command_text": str(command_text or "").strip(),
                "action_name": str(action_name or "").strip().lower(),
                "target": str(target or "").strip(),
                "success": bool(success),
                "replayable": bool(replayable),
                "requires_confirmation": bool(requires_confirmation),
                "timestamp": now,
            }
            if target:
                act_l = action_name.strip().lower()
                if act_l in ("launch_app", "open_app"):
                    self.record_entity("app", target)
                    self.record_entity("last_target", target)
                elif act_l in ("open_folder",):
                    self.record_entity("folder", target)
                    self.record_entity("last_target", target)
                elif act_l in ("search_files", "find_and_open_file", "find_file"):
                    self.record_entity("file", target)
                    self.record_entity("last_target", target)
                elif act_l in ("window_control",):
                    self.record_entity("window", target)
                    self.record_entity("last_target", target)

    def _prune_recent_actions(self, now: float) -> None:
        cutoff = max(self._duplicate_window_seconds, 10.0)
        stale_keys = [k for k, ts in self._recent_actions.items() if (now - ts) > cutoff]
        for k in stale_keys:
            self._recent_actions.pop(k, None)

    @staticmethod
    def _action_fingerprint(action_name: str, target: str) -> str:
        norm_act = re.sub(r"\s+", " ", str(action_name or "").strip().lower())
        norm_tgt = re.sub(r"\s+", " ", str(target or "").strip().lower())
        return f"{norm_act}::{norm_tgt}"

    def is_duplicate_action(self, action_name: str, target: str) -> bool:
        if self._duplicate_window_seconds <= 0:
            return False
        now = self._time()
        fp = self._action_fingerprint(action_name, target)
        with self._lock:
            self._prune_recent_actions(now)
            prev_ts = self._recent_actions.get(fp)
            if prev_ts is None:
                return False
            return (now - prev_ts) < self._duplicate_window_seconds

    def get_last_action(self) -> Optional[Dict[str, Any]]:
        now = self._time()
        with self._lock:
            if not self._last_action:
                return None
            if (now - self._last_action["timestamp"]) > self._stale_after_seconds:
                self._last_action = None
                return None
            return dict(self._last_action)

    def sync_external_history(self, external_history: Optional[List[Dict[str, str]]]) -> None:
        """Preserves any turns added externally (e.g., tests pre-populating daemon.conversation_history)."""
        if not external_history:
            return
        with self._lock:
            existing_pairs = [(t.role, t.content) for t in self._turns]
            ext_pairs = [
                (str(m.get("role", "user")), str(m.get("content", "")).strip())
                for m in external_history
                if isinstance(m, dict) and str(m.get("content", "")).strip()
            ]
            if ext_pairs == existing_pairs:
                return
            # Append only external messages not yet reflected when lengths differ
            if len(ext_pairs) > len(existing_pairs) and ext_pairs[: len(existing_pairs)] == existing_pairs:
                now = self._time()
                for role, content in ext_pairs[len(existing_pairs) :]:
                    self._turns.append(ConversationTurn(role=role, content=content, timestamp=now, route="external"))
                if len(self._turns) > self._max_turns:
                    self._turns = self._turns[-self._max_turns :]
            elif not self._turns:
                now = self._time()
                for role, content in ext_pairs[-self._max_turns :]:
                    self._turns.append(ConversationTurn(role=role, content=content, timestamp=now, route="external"))

    def export_history(self) -> List[Dict[str, str]]:
        """Returns full bounded history as plain role/content dicts (backward compatible)."""
        with self._lock:
            return [t.to_message() for t in self._turns]

    def get_context_messages(
        self,
        *,
        max_messages: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """
        Returns fresh, relevant recent turns within message and character budgets,
        dropping stale turns so unrelated prior topics do not skew new requests.
        Always preserves at least the most recent user message if present.
        """
        msg_cap = max_messages if max_messages is not None else self._max_context_messages
        char_cap = max_chars if max_chars is not None else self._max_context_chars
        now = self._time()

        with self._lock:
            fresh = [
                t for t in self._turns
                if (now - t.timestamp) <= self._stale_after_seconds
            ]
            if not fresh and self._turns:
                # Keep only the very latest turn (e.g., the just-recorded user utterance)
                fresh = [self._turns[-1]]

            selected: List[ConversationTurn] = []
            total_chars = 0
            for turn in reversed(fresh):
                if len(selected) >= msg_cap:
                    break
                turn_len = len(turn.content)
                if selected and (total_chars + turn_len) > char_cap:
                    break
                selected.append(turn)
                total_chars += turn_len
            selected.reverse()
            return [t.to_message() for t in selected]

    # ------------------------------------------------------------------
    # Clarification state
    # ------------------------------------------------------------------

    def get_pending_clarification(self) -> Optional[PendingClarification]:
        now = self._time()
        with self._lock:
            if self._pending_clarification is None:
                return None
            if (now - self._pending_clarification.created_at) > self._clarification_ttl_seconds:
                self._pending_clarification = None
                return None
            return self._pending_clarification

    def set_pending_clarification(self, original_task: str, question: str, expected_slot: str) -> str:
        """
        Stores the pending clarification and avoids repeating the exact same question verbatim.
        Returns the question text to speak.
        """
        now = self._time()
        with self._lock:
            existing = self._pending_clarification
            if (
                existing is not None
                and (now - existing.created_at) <= self._clarification_ttl_seconds
                and existing.expected_slot == expected_slot
            ):
                existing.asked_count += 1
                existing.created_at = now
                if existing.asked_count >= 2:
                    return f"Just a name or value is enough for {expected_slot}, sir—or say something else to move on."
                return existing.question

            self._pending_clarification = PendingClarification(
                original_task=str(original_task or "").strip(),
                question=str(question or "").strip(),
                expected_slot=str(expected_slot or "").strip(),
                created_at=now,
                asked_count=1,
            )
            return self._pending_clarification.question

    def clear_pending_clarification(self) -> None:
        with self._lock:
            self._pending_clarification = None

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            self._entities.clear()
            self._last_action = None
            self._recent_actions.clear()
            self._pending_clarification = None

    # ------------------------------------------------------------------
    # Intent classification & follow-up reference resolution
    # ------------------------------------------------------------------

    def classify_intent(self, user_text: str, *, known_apps: Optional[Any] = None) -> IntentClassification:
        """
        Classifies user utterance conservatively so tools only run on clear, high-confidence intent.
        Does NOT execute any tools itself.
        """
        cleaned = _clean_utterance(user_text)
        lower = cleaned.lower().strip()
        if not lower:
            raw_clean = str(user_text or "").strip()
            if raw_clean and _GREETING_RE.match(raw_clean):
                return IntentClassification(
                    intent=IntentType.CONVERSATIONAL,
                    normalized_text=raw_clean,
                    confidence="high",
                    reason="greeting_only",
                )
            return IntentClassification(
                intent=IntentType.AMBIGUOUS,
                normalized_text=cleaned,
                confidence="low",
                reason="empty_utterance",
                clarification_question="How can I help you, sir?",
            )

        # 1. Sleep command (highest priority explicit exit)
        if _SLEEP_RE.match(lower):
            return IntentClassification(
                intent=IntentType.SLEEP,
                normalized_text=cleaned,
                confidence="high",
                reason="sleep_phrase",
            )

        # 2. Check if user is answering an active clarification
        pending = self.get_pending_clarification()
        if pending is not None:
            # New clear question, greeting, or full new command supersedes pending clarification
            if _GREETING_RE.match(lower) or _QUESTION_RE.search(lower) or _MULTI_STEP_CONN_RE.search(lower):
                self.clear_pending_clarification()
            elif _SHORT_CLEAR_RE.match(cleaned) and not _UNDERSPECIFIED_RE.match(lower):
                resolved = self._merge_clarification_answer(pending, cleaned)
                if resolved is not None:
                    self.clear_pending_clarification()
                    return IntentClassification(
                        intent=IntentType.DESKTOP_COMMAND,
                        normalized_text=cleaned,
                        confidence="high",
                        reason=f"clarification_resolved:{pending.expected_slot}",
                        resolved_command=resolved,
                    )

        # 3. Follow-up replay / references (must run before generic 'do...' question check)
        if _REPLAY_RE.match(lower):
            last_act = self.get_last_action()
            if last_act and last_act.get("replayable") and last_act.get("command_text"):
                return IntentClassification(
                    intent=IntentType.FOLLOWUP_REFERENCE,
                    normalized_text=cleaned,
                    confidence="high",
                    reason="replay_last_action",
                    resolved_command=last_act["command_text"],
                    requires_confirmation=bool(last_act.get("requires_confirmation", False)),
                    is_explicit_replay=True,
                )
            q = self.set_pending_clarification(
                original_task=cleaned,
                question="I don't have a recent action to repeat, sir. Which command would you like me to run?",
                expected_slot="command",
            )
            return IntentClassification(
                intent=IntentType.AMBIGUOUS,
                normalized_text=cleaned,
                confidence="low",
                reason="no_recent_action_to_replay",
                clarification_question=q,
            )

        # 4. Greetings & conversational questions never get forced into desktop commands
        if _GREETING_RE.match(lower) and not _MULTI_STEP_CONN_RE.search(lower):
            return IntentClassification(
                intent=IntentType.CONVERSATIONAL,
                normalized_text=cleaned,
                confidence="high",
                reason="greeting_or_social",
            )

        if _QUESTION_RE.search(lower) and not _EXPLICIT_DESKTOP_HINT_RE.match(lower):
            return IntentClassification(
                intent=IntentType.CONVERSATIONAL,
                normalized_text=cleaned,
                confidence="high",
                reason="question_or_explanation",
            )

        # 5. Multi-step compound requests -> hand to ModelRouter with full ToolRegistry
        if _MULTI_STEP_CONN_RE.search(lower):
            return IntentClassification(
                intent=IntentType.MULTI_STEP,
                normalized_text=cleaned,
                confidence="high",
                reason="multi_step_command",
            )

        # 6. Follow-up open reference: "open it" / "open that"
        if _OPEN_REF_RE.match(lower):
            resolved = self._resolve_open_reference()
            if resolved:
                return IntentClassification(
                    intent=IntentType.FOLLOWUP_REFERENCE,
                    normalized_text=cleaned,
                    confidence="high",
                    reason="resolved_open_reference",
                    resolved_command=resolved,
                )
            q = self.set_pending_clarification(
                original_task="open",
                question="What would you like me to open, sir?",
                expected_slot="app or file name",
            )
            return IntentClassification(
                intent=IntentType.AMBIGUOUS,
                normalized_text=cleaned,
                confidence="low",
                reason="missing_open_referent",
                clarification_question=q,
            )

        # 7. Follow-up close reference: "close it" / "close that" (confirmation required!)
        if _CLOSE_REF_RE.match(lower):
            target = self.get_entity("window") or self.get_entity("app")
            if target:
                return IntentClassification(
                    intent=IntentType.FOLLOWUP_REFERENCE,
                    normalized_text=cleaned,
                    confidence="high",
                    reason="resolved_close_reference",
                    resolved_command=f"close {target}",
                    requires_confirmation=True,
                )
            q = self.set_pending_clarification(
                original_task="close",
                question="Which window would you like me to close, sir?",
                expected_slot="window name",
            )
            return IntentClassification(
                intent=IntentType.AMBIGUOUS,
                normalized_text=cleaned,
                confidence="low",
                reason="missing_close_referent",
                clarification_question=q,
            )

        # 8. Follow-up window action reference: "minimize it" / "maximize that" / "restore it"
        win_ref_m = _WINDOW_REF_RE.match(lower)
        if win_ref_m:
            verb = win_ref_m.group(1).lower()
            target = self.get_entity("window") or self.get_entity("app")
            if target:
                return IntentClassification(
                    intent=IntentType.FOLLOWUP_REFERENCE,
                    normalized_text=cleaned,
                    confidence="high",
                    reason=f"resolved_window_{verb}",
                    resolved_command=f"{verb} {target}",
                )
            q = self.set_pending_clarification(
                original_task=verb,
                question=f"Which window would you like me to {verb}, sir?",
                expected_slot="window name",
            )
            return IntentClassification(
                intent=IntentType.AMBIGUOUS,
                normalized_text=cleaned,
                confidence="low",
                reason="missing_window_referent",
                clarification_question=q,
            )

        # 9. Clearly underspecified single action verbs ("open", "find", "set volume", "do it")
        under_m = _UNDERSPECIFIED_RE.match(lower)
        if under_m:
            verb = under_m.group(1).lower()
            if "volume" in verb:
                slot, question = "volume percent", "What volume percentage would you like, sir?"
            elif verb in ("find", "search"):
                slot, question = "file name", "Which file would you like me to search for, sir?"
            elif verb == "close":
                slot, question = "window name", "Which window would you like me to close, sir?"
            elif verb in ("open", "launch", "start"):
                slot, question = "app or file name", "What would you like me to open, sir?"
            else:
                slot, question = "details", "Could you tell me a bit more about what you'd like me to do, sir?"
            q = self.set_pending_clarification(original_task=verb, question=question, expected_slot=slot)
            return IntentClassification(
                intent=IntentType.AMBIGUOUS,
                normalized_text=cleaned,
                confidence="low",
                reason=f"underspecified_{verb}",
                clarification_question=q,
            )

        # 10. Explicit known desktop command check
        if known_apps is not None:
            app_m = _APP_ALIAS_RE.match(lower)
            if app_m and app_m.group(1).strip() in known_apps:
                return IntentClassification(
                    intent=IntentType.DESKTOP_COMMAND,
                    normalized_text=cleaned,
                    confidence="high",
                    reason="explicit_allowlisted_app",
                    resolved_command=cleaned,
                )
            if lower in known_apps:
                return IntentClassification(
                    intent=IntentType.DESKTOP_COMMAND,
                    normalized_text=cleaned,
                    confidence="high",
                    reason="bare_allowlisted_app",
                    resolved_command=cleaned,
                )

        if _EXPLICIT_DESKTOP_HINT_RE.match(lower):
            return IntentClassification(
                intent=IntentType.DESKTOP_COMMAND,
                normalized_text=cleaned,
                confidence="medium",
                reason="desktop_command_hint",
            )

        # 11. Default safely to conversational AI (never guess a tool execution!)
        return IntentClassification(
            intent=IntentType.CONVERSATIONAL,
            normalized_text=cleaned,
            confidence="medium",
            reason="default_conversational",
        )

    def _resolve_open_reference(self) -> Optional[str]:
        """Picks the freshest unambiguous entity for 'open it' / 'open that'."""
        now = self._time()
        with self._lock:
            candidates: List[Tuple[float, int, str, str]] = []
            for kind in ("file", "folder", "app"):
                item = self._entities.get(kind)
                if not item:
                    continue
                val, ts, seq = item
                if (now - ts) <= self._stale_after_seconds:
                    candidates.append((ts, seq, kind, val))
            if not candidates:
                return None
            candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, _seq, kind, val = candidates[0]
            if kind == "file":
                return f"open file {val}"
            if kind == "folder":
                return f"open folder {val}"
            return f"open {val}"

    @staticmethod
    def _merge_clarification_answer(pending: PendingClarification, answer: str) -> Optional[str]:
        task = pending.original_task.lower().strip()
        ans = answer.strip()
        if not ans:
            return None
        if task in ("open", "launch", "start"):
            folder_m = _FOLDER_EXTRACT_RE.fullmatch(ans)
            if folder_m:
                return f"open folder {folder_m.group(1).lower()}"
            return f"open {ans}"
        if task in ("find", "search"):
            return f"find file {ans}"
        if "volume" in task:
            num_m = re.search(r"\b(\d{1,3})\b", ans)
            if num_m:
                return f"set volume to {num_m.group(1)}%"
            return None
        if task == "close":
            return f"close {ans}"
        return None
