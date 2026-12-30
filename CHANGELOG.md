# Changelog

All notable milestones for **ADAM — Agentic Digital Intelligence Platform** (`v1.0.0`).

## [1.0.0] — 2026-12-30

### Public Release Hardening
- Replaced hardcoded user-specific Vosk fallback paths with a portable `Path.home()`-based default in `adam/config.py` and `adam/audio.py` while preserving `VOSK_MODEL_PATH` and explicit constructor overrides.
- Added portable `permissions.example.json` with `%USERPROFILE%` / `%PROJECT_DIR%` placeholders, excluded local `permissions.json` from Git, and made first-run initialization non-destructive on corrupt JSON.
- Made `scripts/setup_autostart.ps1` and `scripts/uninstall_autostart.ps1` resolve the project directory dynamically from `$PSScriptRoot` (removed hardcoded paths and UTF-8 BOM).
- Updated `README.md`, `ROADMAP.md`, `ADAM.md`, `docs/USER_GUIDE.md`, and `docs/TROUBLESHOOTING.md` to match v1.0.0 capabilities and clearly distinguish implemented vs. planned features.
- Hardened `.gitignore` across env files, credentials/tokens, SQLite databases/WAL/SHM files, logs, recordings, backups, caches, and runtime data.
- Added `vosk>=0.3.45` to `requirements.txt`.

### Final Integration & Production Readiness (v1)
- Added bounded untrusted memory block extraction (`extract_bounded_memory_block`, max `380` chars) to `adam/ollama_adapter.py` so local Ollama fallback receives relevant user memories inside `OLLAMA_NUM_CTX=2048`.
- Added end-to-end acceptance test suite (`tests/test_v1_end_to_end.py`) covering all 10 core workflows.
- Updated `README.md` and added `docs/ARCHITECTURE.md`, `docs/USER_GUIDE.md`, `docs/SECURITY.md`, and `docs/TROUBLESHOOTING.md`.
- Static safety scan verified zero `shell=True`, `os.system`, `eval`, or `exec` calls in production modules.

### Phases 6–7 — Productivity & Developer Intelligence
- Added `adam/productivity.py` (SQLite reminders with natural time parsing, single bounded scheduler, atomic duplicate prevention, missed-reminder restart recovery, daily planner CRUD, preview/confirm/undo file organization).
- Added `adam/developer.py` (bounded project inspection excluding secrets/deps, Python AST syntax analysis, restricted `shell=False` `pytest` runner with timeout/cancel, diff-previewed atomic code edits with backups, safe read-only Git with gated writes).

### Phase 5 — Persistent Memory & Personalization
- Added `adam/memory.py` (local SQLite DB with categories, credential rejection, explicit consent, disable/enable toggle, ephemeral session mode, duplicate collapse, relevance scoring, corruption recovery, confirmation-gated delete-all).

### Phase 4A & 4B — Natural Conversation & Multi-Step Task Planning
- Added `adam/conversation.py` (structured multi-turn context, stale pruning, entity memory, follow-up references, clarification retention, duplicate guard, intent classification).
- Added `adam/planner.py` (numbered dependency-aware plans routed solely through `ToolRegistry`, safe read-only retries, confirmation pause/resume, cancellation).

### Phases 2C & 3C — Bluetooth Audio, App Detection & Desktop Isolation
- Added dynamic Windows CoreAudio input/output endpoint monitoring, PortAudio cache refresh on switch, conservative device classification, and dynamic `pygame.mixer` switching (`adam/audio.py`, `adam/voice.py`).
- Added Windows App Paths registry discovery (`HKCU`/`HKLM`, 64/32-bit), Chrome/Edge/VS Code/`code`/Windows Terminal aliases, 12s cold-start window polling with WebView2/helper rejection, and fail-closed `WinSta0\Default` desktop isolation guard (`adam/tools.py`).

### Phases 0–3B.1 — Foundation, Security, Hybrid AI Router & Windows Controls
- Security hardening (`shell=False`, safe file extensions, symlink rejection, header API auth, authenticated framed IPC, redacted diagnostics).
- Unified `ToolRegistry` with Pydantic validation and native Gemini function calling.
- Hybrid `ModelRouter` (Gemini primary + loopback-only Ollama fallback with cooldowns, independent timeouts, and 6-tool context-budget compaction).
- Phase 2B microphone stall watchdog and recovery without reloading Vosk.
- Phase 3B window, clipboard, battery/disk, media, URL, folder, and lock controls.
