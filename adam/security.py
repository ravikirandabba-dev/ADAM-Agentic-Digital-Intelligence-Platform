"""
Shared Security Utilities for ADAM.
Provides:
- Secret / PII redaction for logs and in-memory diagnostics.
- Safe user-facing error sanitization (never leaks keys, URLs, or raw HTTP bodies).
- Per-user local IPC authentication token management (constant-time verification).
- Length/newline-framed JSON socket helpers (eliminates fixed-buffer truncation).
"""

import hmac
import json
import os
import re
import secrets
import socket
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IPC_TOKEN_FILE = PROJECT_ROOT / ".adam_ipc_token"
MAX_IPC_MESSAGE_BYTES = 1_048_576  # 1 MiB safety limit

# Patterns for redacting secrets from logs/diagnostics/errors
_REDACTION_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    # Query-string secrets: key=..., token=..., access_token=..., api_key=...
    (re.compile(r"([?&](?:key|api_key|token|access_token|refresh_token|client_secret|password)=)[^&\s\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    # Authorization headers
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(xi-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-api-key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
    # Known token prefixes
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bntn_[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsecret_[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}\b"), "[REDACTED_TOKEN]"),
    # Key-value secret assignments
    (re.compile(r"((?:api[_\-]?key|password|passwd|client[_\-]?secret|refresh[_\-]?token|access[_\-]?token|notion[_\-]?token)\s*[:=]\s*['\"]?)[^'\"\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
)

_URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)


def redact_sensitive(text: str) -> str:
    """Redacts API keys, OAuth tokens, auth headers, and secret assignments from text."""
    if not text:
        return ""
    result = str(text)
    for pattern, replacement in _REDACTION_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def sanitize_error_message(
    err: Any,
    fallback: str = "I ran into a problem completing that, sir.",
    service_name: Optional[str] = None,
) -> str:
    """
    Converts an exception or upstream error string into a concise, safe,
    user-facing message with zero raw URLs, keys, HTTP bodies, or stack traces.
    """
    raw = redact_sensitive(str(err) if err is not None else "")
    lower = raw.lower()
    svc = service_name or "the service"

    if "401" in lower or "unauthorized" in lower or "invalid api key" in lower or "invalid_key" in lower:
        return f"Authentication failed for {svc}, sir. Please check your local credentials."
    if "402" in lower or "payment required" in lower or "payment_required" in lower:
        return f"{svc} returned payment required, sir."
    if "403" in lower or "permission denied" in lower or "forbidden" in lower:
        return f"Access was denied by {svc}, sir."
    if "404" in lower or "not found" in lower:
        return f"The requested resource or model wasn't found on {svc}, sir."
    if "429" in lower or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return f"{svc} rate limit or quota was reached, sir. Please try again shortly."
    if "timeout" in lower or "timed out" in lower:
        return f"The request to {svc} timed out, sir."
    if "connection" in lower or "network" in lower or "dns" in lower or "connecterror" in lower:
        return f"I couldn't reach {svc}, sir. Please check your network connection."

    # Never speak raw JSON payloads, HTML bodies, or URLs
    if any(marker in raw for marker in ("{", "}", "http://", "https://", "<!DOCTYPE", "<html")):
        return fallback

    cleaned = _URL_PATTERN.sub("[redacted-url]", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) > 140:
        return fallback
    return cleaned


def get_or_create_ipc_token() -> str:
    """
    Loads or generates the per-user local IPC authentication token.
    Environment variable ADAM_IPC_TOKEN overrides the token file (useful for tests).
    """
    env_tok = os.getenv("ADAM_IPC_TOKEN", "").strip()
    if env_tok:
        return env_tok

    if IPC_TOKEN_FILE.exists():
        existing = IPC_TOKEN_FILE.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing

    token = secrets.token_hex(32)
    IPC_TOKEN_FILE.write_text(token, encoding="utf-8")
    # Best-effort tighten file permissions on Windows using icacls is skipped at runtime
    # to avoid subprocess overhead; token file is gitignored and inside user-controlled C:\ADAM.
    return token


def verify_ipc_token(provided: Optional[str], expected: Optional[str] = None) -> bool:
    """Constant-time verification of the local IPC token."""
    if not provided or not isinstance(provided, str):
        return False
    exp = expected if expected is not None else get_or_create_ipc_token()
    if not exp:
        return False
    return hmac.compare_digest(provided.strip(), exp.strip())


def send_framed_json(sock: socket.socket, payload: Dict[str, Any]) -> None:
    """Sends a single newline-delimited JSON message over a TCP socket."""
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    if len(encoded) > MAX_IPC_MESSAGE_BYTES:
        raise ValueError("IPC message exceeds maximum allowed size.")
    sock.sendall(encoded)


def recv_framed_json(sock: socket.socket, max_bytes: int = MAX_IPC_MESSAGE_BYTES) -> Optional[Dict[str, Any]]:
    """
    Reads a single newline-delimited JSON message from a TCP socket.
    Loops until newline or EOF, respecting max_bytes safety cap.
    """
    chunks = []
    total = 0
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        nl_idx = chunk.find(b"\n")
        if nl_idx != -1:
            part = chunk[:nl_idx]
            total += len(part)
            if total > max_bytes:
                raise ValueError("IPC message exceeds maximum allowed size.")
            chunks.append(part)
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("IPC message exceeds maximum allowed size.")
        chunks.append(chunk)

    raw = b"".join(chunks).decode("utf-8", errors="strict").strip()
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("IPC payload must be a JSON object.")
    return data
