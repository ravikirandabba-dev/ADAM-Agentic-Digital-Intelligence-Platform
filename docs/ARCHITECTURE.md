# ADAM v1 — System Architecture

## High-Level Pipeline

```text
Microphone (Realtek / Bluetooth Hands-Free)
   │
   ▼
UnifiedAudioPipeline (adam/audio.py)
  ├─ Local offline Vosk wake-word detection ("Adam" / "Hey Adam")
  ├─ Single-flight watchdog + PortAudio refresh on stall/device switch
  └─ Speech capture + endpointing + "stop" interruption monitor
   │
   ▼
AdamDaemon (adam_daemon.py) — Authenticated IPC (127.0.0.1:48123)
  ├─ 1. Sleep check
  ├─ 1b. TaskPlanner cancel / resume / confirm (adam/planner.py)
  ├─ 1c. MemoryManager explicit commands (adam/memory.py)
  ├─ 1d. ProductivityManager reminders, tasks, org preview (adam/productivity.py)
  ├─ 1e. DeveloperAssistant inspect, AST, pytest, diffs, Git (adam/developer.py)
  ├─ 2. ConversationManager intent & clarification (adam/conversation.py)
  ├─ 3. Follow-up confirmation gate ("close it", etc.)
  ├─ 4. Desktop fast path + duplicate guard (adam/tools.py)
  ├─ 4b. Structured MULTI_STEP plan → ToolRegistry.execute()
  └─ 5. ModelRouter (adam/model_router.py)
         ├─ Primary: GeminiModelAdapter (adam/models.py)
         └─ Fallback: OllamaModelAdapter (adam/ollama_adapter.py, loopback-only, 2048 ctx)
             └─ All tool calls execute exclusively through ToolRegistry (adam/integrations/registry.py)
   │
   ▼
UnifiedVoiceManager (adam/voice.py)
  ├─ Edge Neural TTS (default: en-US-GuyNeural)
  ├─ ElevenLabs (optional; 402-safe fallback)
  └─ Windows SAPI5 offline fallback
   └─ Dynamic pygame.mixer output-endpoint switching (speakers ↔ Bluetooth)
```

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `adam_daemon.py` | Single-instance mutex, IPC server, lifecycle orchestration, graceful shutdown |
| `adam/audio.py` | Single mic stream, Vosk wake-word, health watchdog, Bluetooth input/output endpoint monitoring |
| `adam/voice.py` | TTS synthesis/playback, interruption cancellation, dynamic output switching |
| `adam/conversation.py` | Multi-turn context, stale pruning, entity memory, intent classification, clarification TTL, duplicate guard |
| `adam/planner.py` | Structured numbered plans, dependency enforcement, safe read-only retries, confirmation pause/resume |
| `adam/memory.py` | Local SQLite user memory, credential filtering, duplicate collapse, bounded untrusted retrieval |
| `adam/productivity.py` | Local SQLite reminders, bounded scheduler thread, missed-reminder recovery, task CRUD, safe file organization |
| `adam/developer.py` | Approved project scanning, Python AST analysis, restricted `pytest` runner, diff-preview atomic edits, safe Git |
| `adam/model_router.py` | Gemini primary + Ollama fallback, cooldowns, duplicate-execution prevention |
| `adam/ollama_adapter.py` | Loopback-only Ollama HTTP adapter, intent-aware 6-tool compaction, bounded memory extraction |
| `adam/tools.py` | Allowlisted app resolver (PATH → App Paths → fallbacks), `WinSta0\Default` desktop isolation guard, desktop controls |
| `adam/integrations/registry.py` | Single tool registration, schema validation, permission enforcement, timeout/cancel authority |
| `adam/permissions.py` | Persistent grants, allowed directories, confirmation policy |
| `adam/security.py` | Error sanitization, secret redaction, framed constant-time authenticated IPC |
| `adam/diagnostics.py` | In-memory event tracing (redacted by default; zero raw audio stored) |

## Threading Model

- **Main thread:** Daemon loop + signal handling.
- **`ADAM_AudioWorker`:** Processes 32ms PCM frames without blocking on LLM/file I/O.
- **`ADAM_AudioWatchdog`:** Monitors stream health, frame age, and throttled CoreAudio endpoint changes (2.5s interval).
- **`ADAM_IPCServer`:** Accepts authenticated framed JSON commands from `adam_ctl.py`.
- **`ADAM_ReminderScheduler`:** Polls SQLite every 1.0s; claims due reminders atomically so none fire twice.
- **Shutdown order:** Stop timer → stop TTS → stop audio pipeline → close IPC → stop reminder scheduler → close memory DB → close `ModelRouter` → close mutex.

## Context Budget Design (Ollama `num_ctx=2048`)

- Tool selection caps exported schemas to at most **6 compacted tools** per turn (`_compact_ollama_tool` strips redundant inner parameter descriptions while keeping every validation constraint).
- `extract_bounded_memory_block()` forwards only the tagged untrusted memory summary (capped at **380 chars**) — never the full `ADAM.md` prompt.
- `ConversationManager` enforces bounded recent turns (`max_context_messages=10`, `max_context_chars=2800`) with stale pruning (`300s`).
