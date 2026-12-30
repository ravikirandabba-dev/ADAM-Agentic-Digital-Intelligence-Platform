# ADAM — Agentic Digital Intelligence Platform (v1) — User Guide

## Waking, Speaking, and Sleeping

- **Wake:** Say `"Adam"` (replies `"Yes, sir?"`) or speak in one breath: `"Adam, open Notepad"`.
- **Follow-ups:** Continue speaking within the 15-second follow-up window without repeating `"Adam"`.
- **Interrupt:** Say `"Adam, stop"` while ADAM is speaking.
- **Sleep:** Say `"Adam, go to sleep"`.

---

## Voice Command Reference

### Desktop & Apps
- `"Open Notepad"`, `"Open Google Chrome"`, `"Open Microsoft Edge"`, `"Open VS Code"`, `"Open code"`, `"Open Windows Terminal"`, `"Open Calculator"`, `"Open Paint"`, `"Open Command Prompt"`, `"Open PowerShell"`
- `"Open folder Downloads"` / `"Documents"` / `"Desktop"` / `"Adam"`
- `"Set volume to 40%"`, `"Mute audio"`, `"Unmute audio"`
- `"Play/pause"`, `"Next track"`, `"Previous track"`
- `"List open windows"`, `"Minimize Notepad"`, `"Maximize Chrome"`, `"Switch to Terminal"`
- `"Close Notepad"` *(requires confirmation)*
- `"Lock my workstation"` *(disabled by default via `permissions.json`)*

### Files & System Info
- `"Find the most recently modified text file in Downloads"` *(read-only metadata)*
- `"Open file report"` *(approved safe extensions only)*
- `"Check my system status"` *(live CPU, RAM, connector health)*
- `"Check battery and disk status"`

### Natural Conversation & Follow-ups (Phase 4A)
- `"What are parameters in Python?"`, `"What is 25 times 4?"` → `"What is half of that?"`
- `"Open folder Downloads"` → `"Why?"` *(retains context)*
- `"Open"` → ADAM asks what to open → `"Notepad"`
- `"Open it"` / `"Open that"` *(resolves freshest non-stale entity)*
- `"Close it"` *(asks explicit confirmation before closing)*
- `"Do the same again"` *(replays last non-destructive command)*

### Multi-Step Plans (Phase 4B)
- `"Open Chrome and set my volume to 40%"`
- `"Open my Downloads folder and find the latest PDF"`
- `"Set volume to 25% and then close Notepad"` → say `"yes, confirm"` or `"cancel plan"`
- `"Resume plan"` / `"Cancel plan"`

### Persistent Memory (Phase 5)
- `"Remember that I prefer English."`
- `"Remember my ADAM project is in C drive."`
- `"What do you remember about my project?"`
- `"What projects am I working on?"`
- `"Forget that preference."` / `"Forget <topic>."`
- `"Don't remember this conversation."` *(off the record)*
- `"Disable memory."` / `"Enable memory."`
- `"Delete all memories."` → `"confirm delete all memories"`

### Reminders, Tasks & File Organization (Phase 6)
- `"Remind me to study at 7 PM."`
- `"Remind me tomorrow at 9 AM to check my emails."`
- `"Remind me in 15 minutes to stretch."`
- `"What reminders do I have?"` / `"Cancel reminder study"`
- `"Add task prepare slides with high priority"`
- `"What are my tasks?"` / `"Complete task prepare slides"` / `"Remove task prepare slides"`
- `"Organize downloads"` *(preview only)* → `"confirm organize"` → `"undo organize"`

### Developer Assistant (Phase 7)
- `"Inspect my project"`
- `"Find errors in my project"` *(Python AST syntax scan)*
- `"Explain python file app.py"` / `"Review file utils.py"`
- `"Run tests"` → `"confirm run tests"` *(allowlisted `pytest`, `shell=False`)*
- `"Git status"`, `"Git diff"`, `"Git log"`
- `"Git commit..."` / `"Git push..."` *(blocked pending explicit confirmation)*
- Pending code edits: `"confirm edit"` / `"cancel edit"`

---

## CLI Control (`adam_ctl.py`)

```powershell
cd <project-dir>
.\.venv\Scripts\python.exe adam_ctl.py status
.\.venv\Scripts\python.exe adam_ctl.py probe 12
.\.venv\Scripts\python.exe adam_ctl.py diag
.\.venv\Scripts\python.exe adam_ctl.py diag clear
.\.venv\Scripts\python.exe adam_ctl.py ask "Check my system status"
.\.venv\Scripts\python.exe adam_ctl.py mute
.\.venv\Scripts\python.exe adam_ctl.py unmute
.\.venv\Scripts\python.exe adam_ctl.py set-voice guy   # or ryan | christopher | david
.\.venv\Scripts\python.exe adam_ctl.py quit
```
