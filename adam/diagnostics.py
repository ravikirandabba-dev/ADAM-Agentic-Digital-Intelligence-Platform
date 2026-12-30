"""
In-Memory Diagnostic and Troubleshooting Tracker for ADAM.
Stores a rolling buffer of recent acoustic events, routing decisions, and tool outcomes.
Privacy & Security Guarantees:
- NO raw audio is ever recorded or saved to disk.
- ALL strings pass through secret redaction (API keys, OAuth tokens, headers).
- Sensitive transcript/result/spoken text is REDACTED by default unless explicitly
  enabled for a short troubleshooting session (`adam_ctl.py diag sensitive on`).
"""

import time
import threading
from typing import List, Dict, Any, Optional

from adam.security import redact_sensitive


class DiagnosticTracker:
    _instance = None
    _lock = threading.Lock()

    def __init__(self, max_records: int = 40):
        self._records: List[Dict[str, Any]] = []
        self._max_records = max_records
        self._lock = threading.Lock()
        self._tracing_enabled = True
        self._store_sensitive_content = False

    @classmethod
    def get_instance(cls) -> "DiagnosticTracker":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = DiagnosticTracker()
        return cls._instance

    def set_tracing_enabled(self, enabled: bool):
        with self._lock:
            self._tracing_enabled = bool(enabled)

    def is_tracing_enabled(self) -> bool:
        with self._lock:
            return self._tracing_enabled

    def set_sensitive_logging(self, enabled: bool):
        """Controls whether transcripts/results/spoken content are retained in memory."""
        with self._lock:
            self._store_sensitive_content = bool(enabled)

    def is_sensitive_logging_enabled(self) -> bool:
        with self._lock:
            return self._store_sensitive_content

    def _sanitize_field(self, value: Optional[str], *, sensitive: bool = False) -> Optional[str]:
        if value is None:
            return None
        redacted = redact_sensitive(str(value))
        if sensitive and not self._store_sensitive_content:
            return "[REDACTED - troubleshooting content logging disabled]" if redacted.strip() else None
        return redacted

    def record_event(
        self,
        event_type: str,
        detail: str = "",
        recognized_words: Optional[str] = None,
        action_route: Optional[str] = None,
        result: Optional[str] = None,
        spoken_text: Optional[str] = None
    ):
        """Records a timestamped, redacted diagnostic event into the rolling in-memory buffer."""
        now = time.time()
        time_str = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int((now % 1) * 1000):03d}"
        mono = time.monotonic()

        with self._lock:
            if not self._tracing_enabled and event_type not in ("DAEMON_START", "DAEMON_SHUTDOWN"):
                return

            safe_detail = self._sanitize_field(detail, sensitive=(event_type in ("TRANSCRIBED", "TYPED_COMMAND", "QUEUED_FOR_SPEECH", "WAKE_IGNORED", "WAKE_COMMAND"))) or ""
            record = {
                "timestamp": time_str,
                "monotonic": round(mono, 3),
                "event": event_type,
                "detail": safe_detail,
                "recognized_words": self._sanitize_field(recognized_words, sensitive=True),
                "action_route": self._sanitize_field(action_route, sensitive=False),
                "result": self._sanitize_field(result, sensitive=True),
                "spoken_text": self._sanitize_field(spoken_text, sensitive=True),
            }

            self._records.append(record)
            if len(self._records) > self._max_records:
                self._records.pop(0)

    def get_records(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def get_last_action_summary(self) -> Dict[str, Optional[str]]:
        """Returns the most recent recognized words, selected route, result, and spoken text."""
        with self._lock:
            for rec in reversed(self._records):
                if rec.get("recognized_words") or rec.get("action_route") or rec.get("spoken_text"):
                    return {
                        "last_words": rec.get("recognized_words"),
                        "last_route": rec.get("action_route"),
                        "last_result": rec.get("result"),
                        "last_spoken": rec.get("spoken_text")
                    }
        return {"last_words": None, "last_route": None, "last_result": None, "last_spoken": None}

    def clear(self) -> int:
        with self._lock:
            count = len(self._records)
            self._records.clear()
            return count
