# ADAM v1 — Troubleshooting, Backup & Recovery

## Common Issues

### 1. `"ADAM is running on a hidden background desktop"`
- **Cause:** Daemon was launched from a background service, isolated runner, or remote session instead of your normal Windows desktop (`WinSta0\Default`).
- **Fix:** Stop it with `adam_ctl.py quit` and start it from your own Windows PowerShell window using `ADAM_Assistant.vbs`:
  ```powershell
  Start-Process "wscript.exe" -ArgumentList "`"$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\ADAM_Assistant.vbs`""
  ```

### 2. Microphone Not Responding / Bluetooth Earbuds Switch
- Run `.\.venv\Scripts\python.exe adam_ctl.py status` and verify:
  - `Stream Active: True`, `Worker Alive: True`, `Wake Detector Loaded: True`
  - `Frames Captured` increases on consecutive checks
  - `Microphone Device` and `Speaker/Output` show `[bluetooth]` when earbuds are set as Windows default
- Run `.\.venv\Scripts\python.exe adam_ctl.py probe 12` to watch live frame counts, RMS level, and wake matches without storing raw audio.

### 3. Edge or VS Code Times Out on First Cold Start
- Heavy Chromium/Electron apps use an extended **12-second** cold-start timeout and verify the real main window (rejecting WebView2 and helper processes). If RAM is heavily pressured (>90%), retry once after the process finishes initializing; ADAM will detect and focus the existing window.

### 4. Gemini Daily Quota Cooldown / Ollama Fallback
- Check `adam_ctl.py status` under **AI Model Router**:
  - If `Gemini In Cooldown: True`, ADAM automatically routes to local Ollama (`qwen3:1.7b`, `OLLAMA_NUM_CTX=2048`, `OLLAMA_TIMEOUT_SECONDS=75`).
  - Ensure Ollama is running locally (`http://127.0.0.1:11434`) and `qwen3:1.7b` is installed.
  - Direct desktop commands, memory commands, reminders, tasks, and AST/Git checks work even when both cloud and local models are unavailable.

### 5. ElevenLabs HTTP 402
- Free-tier ElevenLabs keys cannot synthesize library voices via API. ADAM automatically uses **Microsoft Edge Neural TTS** (`en-US-GuyNeural`) and falls back to offline **Windows SAPI5** without crashing or retrying paid endpoints.

---

## Backup & Recovery

- **Data files to back up (stop ADAM first or copy safely):**
  - `data\adam_memory.db`
  - `data\adam_productivity.db`
  - `permissions.json`
  - `.env` *(keep private, never upload)*
- **Automatic corruption recovery:** If either SQLite DB fails `PRAGMA integrity_check`, ADAM quarantines it as `<name>.corrupt.<timestamp>.bak` and initializes a fresh clean database automatically.
- **Undo last file organization:** Say `"Adam, undo organize"`.
- **Restore a code edit backup:** Each confirmed edit saves `<filename>.bak.<timestamp>` beside the modified file.
- **Verify installation health:**
  ```powershell
  cd <project-dir>
  .\.venv\Scripts\python.exe -m pytest -q
  ```
