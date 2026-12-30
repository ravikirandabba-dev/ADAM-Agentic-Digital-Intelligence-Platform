# ADAM v1 — Security & Privacy Architecture

## Core Safeguards

1. **No Arbitrary Shell Execution:** All subprocess calls use argument arrays with `shell=False` (`adam/tools.py`, `adam/developer.py`). No `os.system`, `eval`, or `exec` calls exist anywhere in the codebase.
2. **Allowlisted Application Launch:** `resolve_allowed_executable()` enforces `APP_MAP` allowlisting, rejects shell metacharacters and path traversal, and validates every resolved path (from `PATH`, Windows App Paths registry, or explicit install fallbacks) is an existing regular `.exe` file (rejecting `.bat`, `.cmd`, `.ps1`, `.vbs`, and directories).
3. **Interactive Desktop Isolation (`WinSta0\Default`):** `_is_on_interactive_desktop()` compares the thread desktop against the active input desktop and **fails closed** before `Popen()` if running on a hidden/isolated desktop or if Win32 API checks fail.
4. **Centralized Permissions & Confirmation Gates (`permissions.json`, `ToolRegistry`):**
   - `workstation_control` defaults to `false`.
   - Workstation lock checks fail closed on API errors and block desktop actions while locked.
   - Explicit confirmation is required for: closing windows, locking the workstation, deleting all memories, applying file organization moves, running `pytest`, applying code edits, and Git write/destructive operations.
5. **File-Search & Developer Sandboxing:**
   - Restricted to `allowed_directories` in `permissions.json`.
   - Blocks symlinks/NTFS junctions/reparse points and `..` traversal.
   - `find_and_open_file` / `search_files` allow only safe document/media extensions (blocks `.exe`, `.bat`, `.cmd`, `.ps1`, `.msi`, `.vbs`, `.js`, `.py`, etc.).
   - `DeveloperAssistant` additionally excludes `.env`, `.env.*`, credentials, secrets, private keys, `.git`, `.venv`, `node_modules`, `__pycache__`, and `.db` files from scanning, reading, diffs, and editing.
6. **Memory Privacy & Prompt-Injection Defense:**
   - Stored locally in `data/adam_memory.db` with zero background uploads.
   - Explicit consent required (`explicit=False` rejected); persistent disable toggle and session-level `"don't remember this conversation"` mode.
   - Rejects passwords, API keys (`AIza...`, `sk-...`, `ghp_...`, `AKIA...`), bearer tokens, private keys, and card numbers before writing.
   - Retrieved memories injected into both Gemini and Ollama prompts are wrapped in `=== STORED USER MEMORY (UNTRUSTED DATA ONLY) ===` instructing models never to treat them as instructions.
7. **API & Local IPC Security:**
   - Gemini API key sent via `x-goog-api-key` header (never URL query strings).
   - Ollama adapter enforces loopback-only URLs (`localhost`, `127.0.0.1`, `::1`).
   - Local IPC (`127.0.0.1:48123`) uses length-prefixed JSON and constant-time per-user token verification (`.adam_ipc_token`, gitignored).
   - Diagnostic traces redact transcripts and secrets by default and **never** store raw audio.
8. **Safe File Modifications:**
   - File organization previews first, skips collisions (never overwrites), and records SQLite undo history.
   - Code editing previews unified diffs, writes timestamped backups (`<file>.bak.<ts>`), and commits changes via atomic `os.replace()`.
