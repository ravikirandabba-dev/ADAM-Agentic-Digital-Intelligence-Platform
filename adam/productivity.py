"""
Productivity & Automation Engine for ADAM (Phase 6).

Local-only SQLite persistence strictly separated from desktop execution and model routing:
- Reminders: natural time parsing, one-time scheduling, restart recovery, honest missed
  reminder reporting, single bounded background scheduler, atomic duplicate prevention.
- Daily Planner: CRUD tasks with priority & optional deadlines, concise spoken summaries.
- File Organization: extension-based categorization, preview-first, explicit confirmation,
  never overwrites existing files, SQLite-backed rollback/undo, allowed-dir containment.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import json
import os
import re
import shutil
import sqlite3
import stat
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import zoneinfo

from adam.config import Settings
from adam.permissions import PermissionsManager
from adam.tools import BLOCKED_FILE_EXTENSIONS, _is_reparse_point, normalize_command_text

DEFAULT_PRODUCTIVITY_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "adam_productivity.db"

_FILE_CATEGORIES: Dict[str, str] = {
    ".pdf": "Documents",
    ".doc": "Documents",
    ".docx": "Documents",
    ".txt": "Documents",
    ".md": "Documents",
    ".rtf": "Documents",
    ".odt": "Documents",
    ".xls": "Spreadsheets",
    ".xlsx": "Spreadsheets",
    ".csv": "Spreadsheets",
    ".ods": "Spreadsheets",
    ".ppt": "Presentations",
    ".pptx": "Presentations",
    ".jpg": "Images",
    ".jpeg": "Images",
    ".png": "Images",
    ".gif": "Images",
    ".webp": "Images",
    ".bmp": "Images",
    ".svg": "Images",
    ".mp3": "Audio",
    ".wav": "Audio",
    ".flac": "Audio",
    ".mp4": "Video",
    ".mkv": "Video",
    ".mov": "Video",
    ".json": "Data",
    ".yaml": "Data",
    ".yml": "Data",
    ".xml": "Data",
    ".zip": "Archives",
    ".7z": "Archives",
    ".tar": "Archives",
    ".gz": "Archives",
}

_VALID_PRIORITIES = frozenset({"low", "medium", "high"})
_MISSED_GRACE_SECONDS = 120.0


@dataclass
class ProductivityCommandResult:
    handled: bool
    success: bool
    action: str
    spoken_reply: str
    requires_confirmation: bool = False
    data: Dict[str, Any] = field(default_factory=dict)


def _get_local_tz():
    try:
        return zoneinfo.ZoneInfo(Settings.USER_TIMEZONE)
    except Exception:
        return datetime.now().astimezone().tzinfo


def parse_natural_time(expr: str, *, now: Optional[datetime] = None) -> Optional[datetime]:
    """
    Parses common natural time expressions into a timezone-aware datetime:
    - 'in 15 minutes', 'in 2 hours', 'in 30 seconds'
    - 'tomorrow at 9 AM', 'tomorrow at 14:30'
    - 'today at 7 PM', 'at 7 PM', 'at 7:30 pm', 'at 19:00'
    """
    ref = now if now is not None else datetime.now(_get_local_tz())
    low = str(expr or "").strip().lower()
    if not low:
        return None

    # 1. Relative: "in N seconds/minutes/hours"
    m_rel = re.search(r"\bin\s+(\d{1,4})\s+(second|sec|minute|min|hour|hr)s?\b", low)
    if m_rel:
        amount = int(m_rel.group(1))
        unit = m_rel.group(2)
        if unit.startswith("sec"):
            return ref + timedelta(seconds=amount)
        if unit.startswith("min"):
            return ref + timedelta(minutes=amount)
        return ref + timedelta(hours=amount)

    # 2. Absolute clock time with optional day qualifier
    is_tomorrow = "tomorrow" in low
    is_today = "today" in low
    m_abs = re.search(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", low)
    if not m_abs:
        return None

    hour = int(m_abs.group(1))
    minute = int(m_abs.group(2) or 0)
    meridiem = (m_abs.group(3) or "").lower()

    if minute < 0 or minute > 59:
        return None
    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
    elif hour < 0 or hour > 23:
        return None
    elif not re.search(r"\bat\s+\d", low) and ":" not in m_abs.group(0):
        # Avoid falsely treating arbitrary bare integers as clock times
        return None

    target = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if is_tomorrow:
        target += timedelta(days=1)
    elif not is_today and target <= ref:
        target += timedelta(days=1)
    return target


def _format_due(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=_get_local_tz())
    return dt.strftime("%I:%M %p on %b %d").lstrip("0")


class ProductivityManager:
    """
    Thread-safe SQLite manager for reminders, daily planner tasks, and
    safe preview/confirm/undo file organization.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        *,
        notify_fn: Optional[Callable[[str], None]] = None,
        time_fn: Callable[[], float] = time.time,
        poll_interval: float = 1.0,
    ):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_PRODUCTIVITY_DB_PATH
        self._notify_fn = notify_fn
        self._time = time_fn
        self._poll_interval = max(0.05, float(poll_interval))
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._db_available = False
        self.recovered_from_corruption = False

        self._stop_event = threading.Event()
        self._scheduler_thread: Optional[threading.Thread] = None
        self._pending_org_plan: Optional[Dict[str, Any]] = None
        self._missed_reminder_notices: List[str] = []

        self._initialize_db()

    # ------------------------------------------------------------------
    # SQLite lifecycle & recovery
    # ------------------------------------------------------------------

    def _initialize_db(self) -> None:
        with self._lock:
            self._close_conn()
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                self._open_and_ensure_schema()
                self._db_available = True
            except sqlite3.DatabaseError:
                self._recover_corrupt_db()
            except OSError:
                self._db_available = False

    def _open_and_ensure_schema(self) -> None:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute("PRAGMA integrity_check;").fetchone()
            if row is None or str(row[0]).lower() != "ok":
                raise sqlite3.DatabaseError("Integrity check failed.")
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.DatabaseError:
                pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    fired_at REAL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    deadline TEXT,
                    completed INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS organize_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    folder TEXT NOT NULL,
                    moves_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    undone INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.commit()
            self._conn = conn
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise

    def _recover_corrupt_db(self) -> None:
        self._close_conn()
        try:
            if self.db_path.exists():
                backup = self.db_path.with_name(f"{self.db_path.name}.corrupt.{int(self._time())}.bak")
                self.db_path.replace(backup)
            for suffix in ("-wal", "-shm"):
                side = Path(str(self.db_path) + suffix)
                if side.exists():
                    try:
                        side.unlink()
                    except OSError:
                        pass
            self._open_and_ensure_schema()
            self._db_available = True
            self.recovered_from_corruption = True
        except Exception:
            self._db_available = False

    def _close_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def is_available(self) -> bool:
        return bool(self._db_available and self._conn is not None)

    def stop(self) -> None:
        self._stop_event.set()
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=2.0)
        self._scheduler_thread = None
        with self._lock:
            self._close_conn()

    # ------------------------------------------------------------------
    # Reminders & bounded scheduler with restart recovery
    # ------------------------------------------------------------------

    def create_reminder(self, title: str, due_at: float) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        clean_title = str(title or "").strip()[:200]
        if not clean_title:
            return False, "Please tell me what to remind you about, sir.", None
        now = self._time()
        if due_at <= now:
            return False, "That reminder time is already in the past, sir. Please pick a future time.", None

        with self._lock:
            if not self.is_available():
                return False, "Reminder storage isn't available right now, sir.", None
            try:
                # Duplicate prevention: avoid exact same pending title within 60 seconds
                dup = self._conn.execute(
                    "SELECT id, due_at FROM reminders WHERE status='pending' AND LOWER(title)=LOWER(?) AND ABS(due_at-?)<60;",
                    (clean_title, float(due_at)),
                ).fetchone()
                if dup is not None:
                    return True, f"You already have a reminder to {clean_title} at {_format_due(float(dup['due_at']))}, sir.", dict(dup)

                cur = self._conn.execute(
                    "INSERT INTO reminders (title, due_at, status, created_at, updated_at) VALUES (?, ?, 'pending', ?, ?);",
                    (clean_title, float(due_at), now, now),
                )
                self._conn.commit()
                rec = {
                    "id": int(cur.lastrowid),
                    "title": clean_title,
                    "due_at": float(due_at),
                    "status": "pending",
                }
                return True, f"Got it, sir. I'll remind you to {clean_title} at {_format_due(float(due_at))}.", rec
            except sqlite3.DatabaseError:
                return False, "I couldn't save that reminder right now, sir.", None

    def list_reminders(self, *, status: str = "pending", limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.is_available():
                return []
            try:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status=? ORDER BY due_at ASC LIMIT ?;",
                    (status, max(1, min(50, int(limit)))),
                ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.DatabaseError:
                return []

    def update_reminder(
        self,
        reminder_id: int,
        *,
        title: Optional[str] = None,
        due_at: Optional[float] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            if not self.is_available():
                return False, "Reminder storage isn't available right now, sir."
            try:
                existing = self._conn.execute(
                    "SELECT * FROM reminders WHERE id=? AND status='pending';", (int(reminder_id),)
                ).fetchone()
                if existing is None:
                    return False, "I couldn't find a pending reminder with that ID, sir."
                new_title = str(title).strip()[:200] if title else str(existing["title"])
                new_due = float(due_at) if due_at is not None else float(existing["due_at"])
                if new_due <= self._time():
                    return False, "That updated time is already in the past, sir."
                self._conn.execute(
                    "UPDATE reminders SET title=?, due_at=?, updated_at=? WHERE id=?;",
                    (new_title, new_due, self._time(), int(reminder_id)),
                )
                self._conn.commit()
                return True, f"I've updated that reminder: {new_title} at {_format_due(new_due)}, sir."
            except sqlite3.DatabaseError:
                return False, "I couldn't update that reminder right now, sir."

    def cancel_reminder(self, reminder_id_or_query: Any) -> Tuple[bool, str]:
        with self._lock:
            if not self.is_available():
                return False, "Reminder storage isn't available right now, sir."
            try:
                if isinstance(reminder_id_or_query, int) or str(reminder_id_or_query).strip().isdigit():
                    rid = int(reminder_id_or_query)
                    cur = self._conn.execute(
                        "UPDATE reminders SET status='cancelled', updated_at=? WHERE id=? AND status='pending';",
                        (self._time(), rid),
                    )
                    self._conn.commit()
                    if cur.rowcount:
                        return True, f"I've cancelled reminder {rid}, sir."
                    return False, "I couldn't find that pending reminder, sir."

                q = str(reminder_id_or_query or "").strip().lower()
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status='pending' ORDER BY due_at ASC;"
                ).fetchall()
                for r in rows:
                    if q and q in str(r["title"]).lower():
                        self._conn.execute(
                            "UPDATE reminders SET status='cancelled', updated_at=? WHERE id=?;",
                            (self._time(), int(r["id"])),
                        )
                        self._conn.commit()
                        return True, f"I've cancelled your reminder to {r['title']}, sir."
                return False, f"I didn't find a pending reminder matching '{q}', sir."
            except sqlite3.DatabaseError:
                return False, "I couldn't cancel that reminder right now, sir."

    def recover_missed_reminders(self, *, grace_seconds: float = _MISSED_GRACE_SECONDS) -> List[Dict[str, Any]]:
        """
        On daemon startup, detects pending reminders that elapsed while ADAM was offline,
        marks them 'missed' honestly (never pretends they fired on time), and records notices.
        """
        now = self._time()
        missed: List[Dict[str, Any]] = []
        with self._lock:
            if not self.is_available():
                return []
            try:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status='pending' AND due_at < ? ORDER BY due_at ASC;",
                    (now - max(0.0, float(grace_seconds)),),
                ).fetchall()
                for r in rows:
                    cur = self._conn.execute(
                        "UPDATE reminders SET status='missed', updated_at=? WHERE id=? AND status='pending';",
                        (now, int(r["id"])),
                    )
                    if cur.rowcount == 1:
                        item = dict(r)
                        item["status"] = "missed"
                        missed.append(item)
                if missed:
                    self._conn.commit()
                    labels = ", ".join(f"{m['title']} (was due {_format_due(float(m['due_at']))})" for m in missed[:3])
                    notice = (
                        f"While I was offline, sir, you missed {len(missed)} reminder{'s' if len(missed) != 1 else ''}: {labels}."
                    )
                    self._missed_reminder_notices.append(notice)
                return missed
            except sqlite3.DatabaseError:
                return []

    def process_due_reminders(self) -> List[Dict[str, Any]]:
        """
        Atomically claims and fires due pending reminders exactly once.
        Safe to invoke both from the scheduler thread and deterministically in tests.
        """
        now = self._time()
        fired: List[Dict[str, Any]] = []
        with self._lock:
            if not self.is_available():
                return []
            try:
                rows = self._conn.execute(
                    "SELECT * FROM reminders WHERE status='pending' AND due_at <= ? ORDER BY due_at ASC;",
                    (now,),
                ).fetchall()
                for r in rows:
                    # Atomic state transition prevents duplicate execution across threads/restarts
                    cur = self._conn.execute(
                        "UPDATE reminders SET status='fired', fired_at=?, updated_at=? WHERE id=? AND status='pending';",
                        (now, now, int(r["id"])),
                    )
                    if cur.rowcount == 1:
                        item = dict(r)
                        item["status"] = "fired"
                        fired.append(item)
                if fired:
                    self._conn.commit()
            except sqlite3.DatabaseError:
                return []

        if self._notify_fn is not None:
            for item in fired:
                try:
                    self._notify_fn(f"Reminder, sir: {item['title']}.")
                except Exception:
                    pass
        return fired

    def start_scheduler(self) -> None:
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            return
        self._stop_event.clear()
        self.recover_missed_reminders()

        def _loop():
            while not self._stop_event.is_set():
                self.process_due_reminders()
                if self._stop_event.wait(timeout=self._poll_interval):
                    break

        self._scheduler_thread = threading.Thread(
            target=_loop, daemon=True, name="ADAM_ReminderScheduler"
        )
        self._scheduler_thread.start()

    def pop_missed_notices(self) -> List[str]:
        with self._lock:
            out = list(self._missed_reminder_notices)
            self._missed_reminder_notices.clear()
            return out

    # ------------------------------------------------------------------
    # Daily Planner (tasks CRUD + summary)
    # ------------------------------------------------------------------

    def add_task(
        self,
        title: str,
        *,
        priority: str = "medium",
        deadline: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        clean = str(title or "").strip()[:200]
        if not clean:
            return False, "Please tell me what task to add, sir.", None
        prio = str(priority or "medium").strip().lower()
        if prio not in _VALID_PRIORITIES:
            prio = "medium"
        dl = str(deadline).strip()[:64] if deadline else None
        now = self._time()

        with self._lock:
            if not self.is_available():
                return False, "Task storage isn't available right now, sir.", None
            try:
                cur = self._conn.execute(
                    "INSERT INTO tasks (title, priority, deadline, completed, created_at, updated_at) VALUES (?, ?, ?, 0, ?, ?);",
                    (clean, prio, dl, now, now),
                )
                self._conn.commit()
                rec = {"id": int(cur.lastrowid), "title": clean, "priority": prio, "deadline": dl, "completed": 0}
                extra = f" (due {dl})" if dl else ""
                return True, f"Added '{clean}' to your task list with {prio} priority{extra}, sir.", rec
            except sqlite3.DatabaseError:
                return False, "I couldn't save that task right now, sir.", None

    def edit_task(
        self,
        task_id: int,
        *,
        title: Optional[str] = None,
        priority: Optional[str] = None,
        deadline: Optional[str] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            if not self.is_available():
                return False, "Task storage isn't available right now, sir."
            try:
                existing = self._conn.execute("SELECT * FROM tasks WHERE id=?;", (int(task_id),)).fetchone()
                if existing is None:
                    return False, "I couldn't find that task, sir."
                new_title = str(title).strip()[:200] if title else str(existing["title"])
                new_prio = str(priority).strip().lower() if priority else str(existing["priority"])
                if new_prio not in _VALID_PRIORITIES:
                    new_prio = str(existing["priority"])
                new_dl = str(deadline).strip()[:64] if deadline is not None else existing["deadline"]
                self._conn.execute(
                    "UPDATE tasks SET title=?, priority=?, deadline=?, updated_at=? WHERE id=?;",
                    (new_title, new_prio, new_dl, self._time(), int(task_id)),
                )
                self._conn.commit()
                return True, f"Updated task {task_id} to '{new_title}' ({new_prio} priority), sir."
            except sqlite3.DatabaseError:
                return False, "I couldn't update that task right now, sir."

    def complete_task(self, task_id_or_query: Any) -> Tuple[bool, str]:
        return self._modify_task_target(task_id_or_query, delete=False)

    def remove_task(self, task_id_or_query: Any) -> Tuple[bool, str]:
        return self._modify_task_target(task_id_or_query, delete=True)

    def _modify_task_target(self, target: Any, *, delete: bool) -> Tuple[bool, str]:
        with self._lock:
            if not self.is_available():
                return False, "Task storage isn't available right now, sir."
            try:
                row = None
                if isinstance(target, int) or str(target).strip().isdigit():
                    row = self._conn.execute("SELECT * FROM tasks WHERE id=?;", (int(target),)).fetchone()
                else:
                    q = str(target or "").strip().lower()
                    for r in self._conn.execute("SELECT * FROM tasks WHERE completed=0 ORDER BY id ASC;").fetchall():
                        if q and q in str(r["title"]).lower():
                            row = r
                            break
                if row is None:
                    return False, "I couldn't find a matching task, sir."
                if delete:
                    self._conn.execute("DELETE FROM tasks WHERE id=?;", (int(row["id"]),))
                    self._conn.commit()
                    return True, f"Removed task '{row['title']}', sir."
                self._conn.execute(
                    "UPDATE tasks SET completed=1, updated_at=? WHERE id=?;",
                    (self._time(), int(row["id"])),
                )
                self._conn.commit()
                return True, f"Marked '{row['title']}' as complete, sir."
            except sqlite3.DatabaseError:
                return False, "I couldn't update that task right now, sir."

    def list_tasks(self, *, include_completed: bool = False, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.is_available():
                return []
            try:
                if include_completed:
                    rows = self._conn.execute(
                        "SELECT * FROM tasks ORDER BY completed ASC, CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, id ASC LIMIT ?;",
                        (max(1, min(100, int(limit))),),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT * FROM tasks WHERE completed=0 ORDER BY CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, id ASC LIMIT ?;",
                        (max(1, min(100, int(limit))),),
                    ).fetchall()
                return [dict(r) for r in rows]
            except sqlite3.DatabaseError:
                return []

    def summarize_pending_tasks(self) -> str:
        pending = self.list_tasks(include_completed=False, limit=10)
        if not pending:
            return "You don't have any pending tasks right now, sir."
        preview = "; ".join(
            f"{t['title']} ({t['priority']}{' due ' + t['deadline'] if t.get('deadline') else ''})"
            for t in pending[:4]
        )
        more = f" plus {len(pending) - 4} more" if len(pending) > 4 else ""
        return f"You have {len(pending)} pending task{'s' if len(pending) != 1 else ''}, sir: {preview}{more}."

    # ------------------------------------------------------------------
    # Safe File Organization (preview -> explicit confirm -> apply -> undo)
    # ------------------------------------------------------------------

    def _resolve_allowed_folder(self, folder_alias_or_path: str) -> Optional[Path]:
        raw = str(folder_alias_or_path or "").strip()
        if not raw or ".." in raw:
            return None
        allowed = PermissionsManager.get_allowed_directories()
        alias = raw.lower()
        for d in allowed:
            if d.name.lower() == alias:
                if d.exists() and d.is_dir() and not _is_reparse_point(d):
                    return d.resolve()
        candidate = Path(raw)
        if candidate.is_absolute() and candidate.exists() and candidate.is_dir() and not _is_reparse_point(candidate):
            res = candidate.resolve()
            for d in allowed:
                try:
                    if res == d.resolve() or res.is_relative_to(d.resolve()):
                        return res
                except (OSError, ValueError):
                    continue
        return None

    def preview_organize_folder(self, folder_alias_or_path: str) -> Tuple[bool, str, Optional[List[Dict[str, str]]]]:
        if not PermissionsManager.check_grant("file_search", action_name="organize_files")[0]:
            return False, "File organization needs the file_search permission enabled, sir.", None

        target = self._resolve_allowed_folder(folder_alias_or_path)
        if target is None:
            return False, f"I can only organize approved folders like Downloads, Documents, or Desktop, sir.", None

        moves: List[Dict[str, str]] = []
        skipped_existing = 0

        try:
            for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_file() or _is_reparse_point(entry):
                    continue
                if entry.name.startswith("."):
                    continue
                ext = entry.suffix.lower()
                if not ext or ext in BLOCKED_FILE_EXTENSIONS:
                    continue
                st = os.lstat(entry)
                if not stat.S_ISREG(st.st_mode):
                    continue
                cat = _FILE_CATEGORIES.get(ext, "Other")
                dst_dir = target / cat
                dst_path = dst_dir / entry.name
                if dst_path.exists():
                    skipped_existing += 1
                    continue
                moves.append({"src": str(entry.resolve()), "dst": str(dst_path), "category": cat})
        except OSError:
            return False, "I couldn't inspect that folder right now, sir.", None

        if not moves:
            note = f" ({skipped_existing} skipped because destination files already exist)" if skipped_existing else ""
            return True, f"There aren't any safe files needing organization in {target.name}, sir{note}.", []

        self._pending_org_plan = {"folder": str(target), "moves": moves}
        counts: Dict[str, int] = {}
        for m in moves:
            counts[m["category"]] = counts.get(m["category"], 0) + 1
        cat_summary = ", ".join(f"{v} to {k}" for k, v in sorted(counts.items()))
        return (
            True,
            f"Preview for {target.name}: {len(moves)} file{'s' if len(moves) != 1 else ''} ready to organize ({cat_summary}). "
            "Say 'confirm organize' to apply it.",
            moves,
        )

    def apply_organize_plan(self, *, confirmed: bool = False) -> Tuple[bool, str]:
        if not self._pending_org_plan:
            return False, "There isn't a pending file-organization preview to apply, sir."
        if not confirmed:
            return False, "Moving files requires your explicit confirmation, sir. Say 'confirm organize' to proceed."

        plan = self._pending_org_plan
        self._pending_org_plan = None
        completed: List[Dict[str, str]] = []
        skipped = 0

        for m in plan["moves"]:
            src = Path(m["src"])
            dst = Path(m["dst"])
            if not src.exists() or _is_reparse_point(src):
                skipped += 1
                continue
            if dst.exists():
                # Never overwrite existing files!
                skipped += 1
                continue
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                completed.append({"src": str(src), "dst": str(dst)})
            except OSError:
                skipped += 1

        if completed:
            with self._lock:
                if self.is_available():
                    try:
                        self._conn.execute(
                            "INSERT INTO organize_history (folder, moves_json, created_at, undone) VALUES (?, ?, ?, 0);",
                            (plan["folder"], json.dumps(completed), self._time()),
                        )
                        self._conn.commit()
                    except sqlite3.DatabaseError:
                        pass

        skip_note = f" ({skipped} skipped safely)" if skipped else ""
        return True, f"Organized {len(completed)} file{'s' if len(completed) != 1 else ''} in {Path(plan['folder']).name}{skip_note}, sir. Say 'undo organize' if you want to roll it back."

    def undo_last_organize(self) -> Tuple[bool, str]:
        with self._lock:
            if not self.is_available():
                return False, "Rollback history isn't available right now, sir."
            try:
                row = self._conn.execute(
                    "SELECT * FROM organize_history WHERE undone=0 ORDER BY id DESC LIMIT 1;"
                ).fetchone()
                if row is None:
                    return False, "There isn't a recent file organization to undo, sir."
                moves = json.loads(str(row["moves_json"]))
                restored = 0
                skipped = 0
                for m in reversed(moves):
                    src = Path(m["src"])
                    dst = Path(m["dst"])
                    if dst.exists() and not src.exists():
                        try:
                            shutil.move(str(dst), str(src))
                            restored += 1
                        except OSError:
                            skipped += 1
                    else:
                        skipped += 1
                self._conn.execute("UPDATE organize_history SET undone=1 WHERE id=?;", (int(row["id"]),))
                self._conn.commit()
                note = f" ({skipped} skipped to avoid overwriting)" if skipped else ""
                return True, f"Restored {restored} file{'s' if restored != 1 else ''} to their original locations{note}, sir."
            except (sqlite3.DatabaseError, ValueError):
                return False, "I couldn't undo the last organization right now, sir."

    # ------------------------------------------------------------------
    # Natural voice command handler
    # ------------------------------------------------------------------

    def handle_command(self, user_text: str) -> ProductivityCommandResult:
        cleaned = normalize_command_text(user_text).strip().rstrip(".")
        low = cleaned.lower()
        if not cleaned:
            return ProductivityCommandResult(False, False, "none", "")

        # --- Reminders ---
        if re.match(r"^(?:what\s+reminders?\s+do\s+i\s+have|list\s+(?:my\s+)?reminders|show\s+(?:my\s+)?reminders)\??$", low):
            rems = self.list_reminders()
            if not rems:
                return ProductivityCommandResult(True, True, "list_reminders", "You don't have any upcoming reminders, sir.")
            text = "; ".join(f"{r['title']} at {_format_due(float(r['due_at']))}" for r in rems[:5])
            return ProductivityCommandResult(True, True, "list_reminders", f"Your upcoming reminders, sir: {text}.", data={"reminders": rems})

        m_cancel_rem = re.match(r"^cancel\s+reminder\s+(.+)$", low)
        if m_cancel_rem:
            ok, msg = self.cancel_reminder(m_cancel_rem.group(1).strip())
            return ProductivityCommandResult(True, ok, "cancel_reminder", msg)

        m_rem_a = re.match(r"^remind\s+me\s+to\s+(.+?)\s+((?:tomorrow|today)\s+at\s+.+|at\s+.+|in\s+\d+\s+(?:sec|second|min|minute|hr|hour)s?)$", cleaned, re.IGNORECASE)
        m_rem_b = re.match(r"^remind\s+me\s+((?:tomorrow|today)\s+at\s+.+?|at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?|in\s+\d+\s+(?:sec|second|min|minute|hr|hour)s?)\s+to\s+(.+)$", cleaned, re.IGNORECASE)
        if m_rem_a or m_rem_b:
            if m_rem_a:
                title, when_str = m_rem_a.group(1).strip(), m_rem_a.group(2).strip()
            else:
                when_str, title = m_rem_b.group(1).strip(), m_rem_b.group(2).strip()
            due_dt = parse_natural_time(when_str)
            if due_dt is None:
                return ProductivityCommandResult(True, False, "create_reminder", f"I didn't understand the time '{when_str}', sir. Try something like 'at 7 PM' or 'in 15 minutes'.")
            ok, msg, rec = self.create_reminder(title, due_dt.timestamp())
            return ProductivityCommandResult(True, ok, "create_reminder", msg, data=rec or {})

        # --- Daily Planner tasks ---
        m_add = re.match(r"^add\s+task\s+(.+?)(?:\s+with\s+(high|medium|low)\s+priority)?$", cleaned, re.IGNORECASE)
        if m_add:
            ok, msg, rec = self.add_task(m_add.group(1).strip(), priority=m_add.group(2) or "medium")
            return ProductivityCommandResult(True, ok, "add_task", msg, data=rec or {})

        m_done = re.match(r"^(?:complete|finish|mark\s+done)\s+task\s+(.+)$", low)
        if m_done:
            ok, msg = self.complete_task(m_done.group(1).strip())
            return ProductivityCommandResult(True, ok, "complete_task", msg)

        m_rm = re.match(r"^(?:remove|delete)\s+task\s+(.+)$", low)
        if m_rm:
            ok, msg = self.remove_task(m_rm.group(1).strip())
            return ProductivityCommandResult(True, ok, "remove_task", msg)

        if re.match(r"^(?:what\s+are\s+my\s+tasks|list\s+(?:my\s+)?tasks|show\s+(?:my\s+)?tasks|summarize\s+(?:my\s+)?tasks|daily\s+tasks)\??$", low):
            return ProductivityCommandResult(True, True, "list_tasks", self.summarize_pending_tasks())

        # --- File organization ---
        if re.match(r"^(?:confirm\s+organize|yes[,\s]+organize)$", low):
            ok, msg = self.apply_organize_plan(confirmed=True)
            return ProductivityCommandResult(True, ok, "organize_apply", msg)

        if re.match(r"^(?:undo\s+organize|rollback\s+organize)$", low):
            ok, msg = self.undo_last_organize()
            return ProductivityCommandResult(True, ok, "organize_undo", msg)

        m_org = re.match(r"^(?:organize|clean\s+up)\s+(?:my\s+|the\s+)?(?:folder\s+)?(\w+)$", low)
        if m_org:
            ok, msg, moves = self.preview_organize_folder(m_org.group(1).strip())
            return ProductivityCommandResult(
                True, ok, "organize_preview", msg,
                requires_confirmation=bool(moves),
                data={"moves": moves or []},
            )

        return ProductivityCommandResult(False, False, "none", "")
