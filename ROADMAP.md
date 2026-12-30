# ADAM Project Roadmap

**Project:** ADAM — Agentic Digital Intelligence Platform  
**Tagline:** *Beyond conversation. Built for intelligent execution.*  
**Platform:** Windows 11 (Hands-Free Background Architecture)

---

## Status Legend
- **Implemented (Automated Verified)** — Code implemented and passing automated pytest coverage.
- **Physical Verification Note** — Live microphone, Bluetooth driver, cold-start GUI, and real account behaviors depend on local Windows hardware/credentials; automated tests do not substitute for physical verification on every machine.
- **Planned (Not Yet Implemented)** — Future work; not included in v1.0.0.

---

## Implemented in v1.0.0

### Foundation & Voice Pipeline (Milestones 1–2, Phases 2B–2C)
- **Silent Background Daemon**: Runs silently via `pythonw.exe` with single-instance Windows mutex protection and no browser/terminal requirement.
- **Portable Autostart Scripts**: `scripts/setup_autostart.ps1` and `scripts/uninstall_autostart.ps1` resolve paths relative to the repository directory.
- **Unified Microphone Pipeline**: Continuous 16 kHz `sounddevice` stream with pre-roll buffering, silence endpointing, stall watchdog recovery (without reloading Vosk), and clean hardware release on quit.
- **Local Spoken-Name Wake Trigger**: Offline Vosk model (`vosk-model-small-en-us-0.15`, portable `Path.home()` default or `VOSK_MODEL_PATH`) detects **"Adam"** / **"Hey Adam"** locally at start of utterance.
- **Spoken Interruption & Neural TTS**: *"Adam, stop"* halts playback promptly; Microsoft Edge Neural TTS default (`en-US-GuyNeural`), ElevenLabs option preserved (402-safe fallback), and offline Windows SAPI5 fallback.
- **Bluetooth & Dynamic Audio Device Support**: CoreAudio input/output monitoring, PortAudio cache refresh on device switch, conservative device classification, and dynamic `pygame.mixer` switching.

### Security, Tool Registry & Hybrid AI Routing (Phases 0–2A)
- **Command & File Security**: Zero `shell=True`, `os.system`, `eval`, or `exec` in production modules; strict allowlisted executable launch; safe file extension allowlist; symlink/junction rejection; traversal blocking; fail-closed workstation lock checks.
- **API, IPC & Diagnostic Security**: Gemini API key sent via `x-goog-api-key` header; loopback-only Ollama adapter; authenticated length-prefixed local IPC (`127.0.0.1:48123`); redacted diagnostics (zero raw audio stored).
- **Unified Tool Registry (`adam/integrations/`)**: Pydantic input validation, centralized permission/confirmation enforcement, native Gemini function calling, bounded tool loops, and consistent `ToolResult` format.
- **Hybrid Model Router (`adam/model_router.py`, `adam/ollama_adapter.py`)**: Gemini primary + local Ollama fallback with cooldown recovery, independent timeouts (`OLLAMA_TIMEOUT_SECONDS=75`), duplicate-tool prevention, and intent-aware 6-tool schema compaction for `num_ctx=2048`.

### Windows Desktop Control & Isolation (Phases 3A–3C)
- **Application Discovery & Cold-Start Verification**: `PATH`, Windows App Paths registry (`HKCU`/`HKLM`, 64/32-bit), and install fallbacks (Chrome, Edge, Notepad, VS Code/`code`, Windows Terminal, Explorer, Calc, Paint, CMD, PowerShell); 12s cold-start polling for Edge/VS Code with WebView2/helper rejection.
- **Desktop Controls**: Verified Explorer `open_folder`, window listing/focus/minimize/maximize/restore/close (`WM_CLOSE`, confirmation-gated), clipboard read/write (size-limited), media keys, live CPU/RAM/battery/disk metrics, validated HTTP/HTTPS URL opening, and workstation locking (disabled by default).
- **Interactive Desktop Isolation Guard**: Fail-closed `WinSta0\Default` desktop verification before launching applications or folders.

### Conversation, Planning, Memory, Productivity & Developer Intelligence (Phases 4A–7, v1)
- **Natural Conversation (`adam/conversation.py`)**: Multi-turn context, stale pruning, entity memory, follow-up references (`"open it"`, `"close that"`, `"do the same again"`), clarification TTL, duplicate guard, and intent classification.
- **Multi-Step Task Planning (`adam/planner.py`)**: Numbered dependency-aware plans routed solely through `ToolRegistry`, safe read-only retries, confirmation pause/resume, and cancellation.
- **Persistent User Memory (`adam/memory.py`)**: Local SQLite (`data/adam_memory.db`), explicit consent, credential rejection, duplicate collapse, relevance-scored bounded retrieval (including capped untrusted block for Ollama), disable/enable toggle, ephemeral mode, corruption recovery, and confirmation-gated delete-all.
- **Productivity & Automation (`adam/productivity.py`)**: Local SQLite reminders (`data/adam_productivity.db`), natural time parsing, single bounded scheduler, missed-reminder restart recovery, daily planner CRUD, and preview/confirm/undo file organization.
- **Developer Assistant (`adam/developer.py`)**: Bounded read-only project inspection (excluding secrets/deps), Python AST syntax checking, restricted `shell=False` `pytest` runner (confirmation-gated), diff-previewed atomic edits with backups, and safe Git status/diff/log with gated writes.
- **Public Release Hardening**: Portable `permissions.example.json`, portable Vosk path default, hardened `.gitignore`, clean docs, and end-to-end automated acceptance tests (`tests/test_v1_end_to_end.py`).

---

## Planned (Not Yet Implemented)

- **Web Browser Content Connector**: Reading/searching web pages and browser automation beyond validated HTTP/HTTPS URL launching.
- **Google Calendar Connector**: Read schedule and manage events (requires Google OAuth; currently `pending_auth` placeholder).
- **Email Integration Connector**: Inbox search and draft preparation (requires Gmail OAuth or IMAP/SMTP; currently `pending_auth` placeholder).
- **Notion Workspace Connector**: Search pages and sync tasks (requires Notion integration token; currently `pending_auth` placeholder).
- **Webcam Hand Gestures & Spatial HUD Overlay**: Real-time hand tracking for pointer control and translucent on-screen workspace.
- **Proactive Morning & Phone Briefings**: Scheduled daily audio briefings and remote delivery when away from the laptop.
