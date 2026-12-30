# ADAM — Agentic Digital Intelligence Platform

> **Beyond conversation. Built for intelligent execution.**

ADAM is an independent, local-first, voice-first Windows personal AI assistant designed to run silently under your normal Windows user session (`WinSta0\Default`) with no browser, localhost UI, or push-to-talk button required.

---

## Key Capabilities (v1.0.0)

- **Hands-Free Voice Pipeline:** Offline local Vosk wake-word detection (`"Adam"` / `"Hey Adam"`), continuous multi-turn conversation, spoken interruption (`"Adam, stop"`), automatic microphone stall recovery, and dynamic Bluetooth earbuds/headset switching (`adam/audio.py`, `adam/voice.py`).
- **Neural Text-to-Speech:** Microsoft Edge Neural TTS (`en-US-GuyNeural` default, `en-GB-RyanNeural` optional) with ElevenLabs support and automatic offline Windows SAPI5 fallback (`adam/voice.py`).
- **Hybrid AI Model Routing:** Google Gemini (`gemini-3-flash-preview`) primary with automatic loopback-only local Ollama (`qwen3:1.7b` recommended on 16 GB laptops) fallback, persistent cooldown/recovery, intent-aware 6-tool schema compaction, and bounded untrusted memory injection (`adam/model_router.py`, `adam/ollama_adapter.py`).
- **Windows Desktop Control & Isolation:** Strict allowlisted app launcher with `PATH`, Windows App Paths registry, and fallback discovery (Chrome, Edge, Notepad, VS Code/`code`, Windows Terminal, Explorer, Calculator, Paint, CMD, PowerShell), cold-start window verification, window management, clipboard, media keys, live CPU/RAM/battery/disk metrics, validated HTTP/HTTPS URL opening, and fail-closed `WinSta0\Default` desktop isolation (`adam/tools.py`).
- **Conversation & Multi-Step Planning:** Multi-turn context tracking, stale pruning, follow-up references (`"open it"`, `"close that"`, `"do the same again"`), clarification memory, duplicate guard, and dependency-aware sequential task planning routed strictly through `ToolRegistry` (`adam/conversation.py`, `adam/planner.py`).
- **Persistent User-Controlled Memory:** Local SQLite memory (`data/adam_memory.db`) with explicit consent, credential rejection, relevance-scored bounded retrieval, disable/enable toggle, ephemeral session mode, corruption quarantine, and confirmation-gated wipe (`adam/memory.py`).
- **Productivity & Automation:** Persistent SQLite reminders (`data/adam_productivity.db`) with natural time parsing, single bounded scheduler, restart recovery/missed-reminder notices, daily planner CRUD, and preview/confirm/undo file organization (`adam/productivity.py`).
- **Developer Intelligence:** Read-only project structure inspection (excluding `.env`/credentials/`.venv`/`node_modules`), Python AST syntax checking, restricted `shell=False` `pytest` runner, diff-previewed atomic code edits with backups, and safe Git status/diff/log with gated writes (`adam/developer.py`).
- **Security & Confirmation Gates:** Zero `shell=True`, `os.system`, `eval`, or `exec` calls in production modules; centralized `PermissionsManager` and `ToolRegistry` enforcement; workstation lock detection (fails closed); authenticated length-prefixed local IPC (`127.0.0.1:48123`); and redacted diagnostics that never store raw audio.

---

## Implemented vs. Planned

| Capability | Status | Notes |
| :--- | :--- | :--- |
| Offline Vosk wake-word (`"Adam"` / `"Hey Adam"`) | Implemented | Automated tests passing; uses portable `Path.home()` default or `VOSK_MODEL_PATH` |
| Edge Neural TTS / ElevenLabs / SAPI5 fallback | Implemented | Automatic fallback when ElevenLabs quota/billing blocks API calls |
| Hybrid Gemini + local Ollama routing | Implemented | Loopback-only Ollama, cooldown recovery, 6-tool compaction |
| Natural conversation & multi-step task planner | Implemented | Follow-up context, clarification TTL, dependency-aware plans |
| Persistent SQLite memory & user controls | Implemented | Local only, consent-gated, secret rejection, wipe confirmation |
| Reminders, daily planner & file organization | Implemented | SQLite persistence, restart recovery, preview/confirm/undo |
| Developer assistant (AST, pytest, diffs, Git) | Implemented | Sandboxed, read-only by default, confirmation-gated writes |
| Desktop control, window mgmt & isolation guard | Implemented | Allowlisted `shell=False`, verified window focus, lock checks |
| Bluetooth & dynamic CoreAudio switching | Implemented | Automated tests passing; live hardware behavior depends on Windows drivers |
| Web browser content lookup / automation | Planned | HTTP/HTTPS URL launching works; web scraping/automation not yet built |
| Google Calendar, Email & Notion connectors | Planned | Placeholder states only (`pending_auth`); OAuth/API clients not yet built |
| Webcam hand gestures & HUD overlay | Planned | Not yet implemented |
| Scheduled morning / phone briefings | Planned | Not yet implemented |

---

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, data flow, and threading model
- [USER_GUIDE.md](docs/USER_GUIDE.md) — Voice commands, CLI controls, and daily workflows
- [SECURITY.md](docs/SECURITY.md) — Permissions, confirmation gates, desktop isolation, and privacy safeguards
- [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Common issues, diagnostics, backups, and recovery
- [ROADMAP.md](ROADMAP.md) — Detailed implemented vs. planned milestone tracker
- [CHANGELOG.md](CHANGELOG.md) — Release history through v1.0.0

---

## Quick Start (Windows 11, Python 3.11)

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/ravikirandabba-dev/ADAM-Agentic-Digital-Intelligence-Platform.git
cd ADAM-Agentic-Digital-Intelligence-Platform
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Download the Offline Vosk Wake-Word Model
Download `vosk-model-small-en-us-0.15` from the official Vosk models page and extract it to:
```text
%USERPROFILE%\.cache\vosk\vosk-model-small-en-us-0.15
```
Alternatively, extract it anywhere and set `VOSK_MODEL_PATH` in `.env`.

### 3. First-Time Local Configuration
```powershell
Copy-Item .env.example .env
Copy-Item permissions.example.json permissions.json
```
- Edit `.env` with your own local settings and optional API keys (never commit `.env`).
- Customize `permissions.json` if needed (gitignored so personal paths stay private). Portable placeholders (`%USERPROFILE%`, `%PROJECT_DIR%`) expand automatically at runtime.
- If `permissions.json` is omitted on first run, ADAM initializes a safe local file using your own user directories (`workstation_control: false`, workstation-lock pause enabled, and confirmation gates active).

### 4. One-Time Autostart Setup (Normal User PowerShell)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_autostart.ps1
```
Installs `ADAM_Assistant.vbs` in your Windows Startup folder so ADAM launches silently on your real interactive desktop (`WinSta0\Default`) at sign-in.

### 5. Manual Native Start / Restart
```powershell
.\.venv\Scripts\python.exe adam_ctl.py quit
Start-Sleep -Seconds 2
Start-Process "wscript.exe" -ArgumentList "`"$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\ADAM_Assistant.vbs`""
Start-Sleep -Seconds 3
.\.venv\Scripts\python.exe adam_ctl.py status
```

### Uninstall Autostart
```powershell
powershell -ExecutionPolicy Bypass -File scripts\uninstall_autostart.ps1
```

---

## Configuration Summary

- **`.env` (gitignored):** `GEMINI_API_KEY`, `GEMINI_MODEL`, `ACTIVE_TTS_PROVIDER`, `EDGE_TTS_VOICE`, `LLM_FALLBACK_ENABLED`, `LOCAL_MODEL_NAME`, `LOCAL_MODEL_URL`, `OLLAMA_NUM_CTX` (code default `4096`; `2048` recommended for 16 GB RAM with `qwen3:1.7b`), `OLLAMA_TIMEOUT_SECONDS` (`75`), `WAKE_TRIGGER` (`spoken_name`), and optional `VOSK_MODEL_PATH`.
- **`permissions.json` (gitignored):** Granular persistent grants (`launch_apps`, `volume_control`, `file_search`, `window_control`, `clipboard_access`, `media_control`, `open_urls`, `workstation_control=false`, and `allowed_directories`).
- **Local Databases (gitignored):** `data\adam_memory.db` and `data\adam_productivity.db` stay 100% local on disk. Corrupt DBs are automatically quarantined as `.corrupt.<timestamp>.bak` and recreated cleanly.

---

## Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
