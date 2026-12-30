"""
CLI Control Utility for ADAM Background Assistant.
Allows inspecting status, viewing short-lived diagnostic transcripts,
clearing troubleshooting traces, muting the microphone, switching voices,
testing questions/commands, or cleanly shutting down Adam.
"""

import sys
import socket
import json
from typing import Dict, Any

# Ensure UTF-8 on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from adam.security import get_or_create_ipc_token, send_framed_json, recv_framed_json

IPC_HOST = "127.0.0.1"
IPC_PORT = 48123


def send_ipc_command(command: str) -> Dict[str, Any]:
    """Sends an authenticated, framed JSON command to the running ADAM daemon."""
    parts = command.strip().split(" ", 1)
    cmd = parts[0].upper() if parts else ""
    arg = parts[1].strip() if len(parts) > 1 else ""
    payload = {
        "token": get_or_create_ipc_token(),
        "cmd": cmd,
        "arg": arg,
    }
    try:
        sock_timeout = 90.0 if cmd == "ASK" else 25.0
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(sock_timeout)
            s.connect((IPC_HOST, IPC_PORT))
            send_framed_json(s, payload)
            data = recv_framed_json(s)
            if not data:
                return {"error": "Empty response from daemon"}
            return data
    except ConnectionRefusedError:
        return {
            "error": "DAEMON_NOT_RUNNING",
            "message": "ADAM background assistant is not currently running. Start it with scripts/setup_autostart.ps1 or .venv\\Scripts\\pythonw.exe adam_daemon.py"
        }
    except Exception as e:
        return {"error": "IPC_ERROR", "message": str(e)}


def print_status(data: Dict[str, Any]):
    print("=" * 60)
    print("                 ADAM Assistant Status")
    print("=" * 60)
    print(f"Daemon Running:     {data.get('running', False)}")
    print(f"Audio Mode:         {str(data.get('mode', 'unknown')).upper()}")
    print(f"Wake Trigger:       {str(data.get('wake_trigger', 'spoken_name')).upper()} (Offline local Vosk model)")
    print(f"Microphone Muted:   {data.get('muted', False)}")
    print(f"Workstation Locked: {data.get('workstation_locked', False)}")
    print(f"Active Voice:       {data.get('active_voice', 'N/A')}")
    print(f"Conversation Turns: {data.get('history_turns', 0)}")
    audio = data.get("audio_health")
    if isinstance(audio, dict):
        print("-" * 60)
        print("AUDIO HEALTH:")
        age = audio.get("last_frame_age_s")
        age_str = f"{age:.2f} seconds" if isinstance(age, (int, float)) else "N/A"
        print(f"  Microphone Device:    {audio.get('device_name', 'Unknown')} [{audio.get('input_device_type', 'unknown')}]")
        if audio.get("output_device_name") is not None:
            print(f"  Speaker/Output:       {audio.get('output_device_name', 'Unknown')} [{audio.get('output_device_type', 'unknown')}]")
        print(f"  Stream Active:        {audio.get('stream_active', False)}")
        print(f"  Worker Alive:         {audio.get('worker_alive', False)}")
        print(f"  Frames Captured:      {audio.get('frame_count', 0)}")
        print(f"  Last Frame Age:       {age_str}")
        print(f"  Callback Errors:      {audio.get('callback_error_count', 0)}")
        print(f"  Stream Recoveries:    {audio.get('stream_reopen_count', 0)}")
        print(f"  Device Reconnections: {audio.get('device_reconnection_count', 0)}")
        print(f"  Last Device Event:    {audio.get('last_device_change_event') or 'None'}")
        print(f"  Microphone Muted:     {audio.get('muted', False)}")
        print(f"  Wake Detector Loaded: {audio.get('vosk_loaded', False)}")
    router = data.get("model_router")
    if isinstance(router, dict):
        print("-" * 60)
        print("AI Model Router:")
        print(f"  Primary Provider:   {router.get('primary_provider', 'unknown')}")
        print(f"  Last Provider Used: {router.get('last_provider_used') or 'None yet'}")
        print(f"  Fallback Enabled:   {router.get('fallback_enabled', False)}")
        in_cd = bool(router.get("gemini_in_cooldown", False))
        cd_rem = router.get("gemini_cooldown_remaining_seconds", 0.0)
        cd_text = f"True ({cd_rem}s remaining)" if in_cd else "False"
        print(f"  Gemini In Cooldown: {cd_text}")
        if router.get("last_fallback_reason"):
            print(f"  Fallback Reason:    {router.get('last_fallback_reason')}")
        print(f"  Ollama Configured:  {router.get('ollama_configured', False)}")
    print("-" * 60)
    print("Recent Recognized Activity:")
    last_words = data.get("last_heard_speech")
    last_route = data.get("last_route")
    last_result = data.get("last_result")
    last_spoken = data.get("last_spoken")
    print(f"  Last Recognized:  {repr(last_words) if last_words else 'None yet'}")
    print(f"  Selected Action:  {last_route if last_route else 'None'}")
    print(f"  Execution Result: {last_result if last_result else 'None'}")
    print(f"  Queued for Speech: {repr(last_spoken) if last_spoken else 'None'}")
    print("-" * 60)
    print("Connected Tools & Integrations:")
    connectors = data.get("connectors", {})
    for key, info in connectors.items():
        st = info.get("status", "unknown")
        marker = "[OK]" if st == "connected" else ("[READY]" if st == "available" else "[PENDING]")
        print(f"  {marker:<9} {info.get('name', key):<24} [{st}]")
        print(f"            {info.get('description', '')}")
    print("=" * 60)


def print_diagnostics(data: Dict[str, Any]):
    records = data.get("records", [])
    tracing = data.get("tracing_enabled", True)
    print("=" * 75)
    print(f"         ADAM Diagnostic Event Trace (In-Memory) [Active: {tracing}]")
    print("=" * 75)
    if not records:
        print("  No diagnostic events recorded yet.")
    else:
        for r in records:
            ts = r.get("timestamp", "")
            evt = r.get("event", "")
            det = r.get("detail", "")
            rec = r.get("recognized_words")
            route = r.get("action_route")
            res = r.get("result")
            spk = r.get("spoken_text")

            line = f"[{ts}] {evt:<20} {det}"
            print(line)
            if rec and evt not in ("TRANSCRIBED", "TYPED_COMMAND"):
                print(f"       -> Words:  {repr(rec)}")
            if route:
                print(f"       -> Route:  {route}")
            if res:
                print(f"       -> Result: {res}")
            if spk:
                print(f"       -> Spoken: \"{spk}\"")
    print("=" * 75)
    print(" Note: Raw audio recording is DISABLED. Only event logs and text are tracked.")
    print(" Tip:  Run 'python adam_ctl.py diag clear' to clear this trace buffer.")
    print("=" * 75)


def run_live_probe(duration_seconds: float = 12.0):
    import time
    print("=" * 72)
    print("       ADAM Real-Time Microphone & Spoken Wake Diagnostic Probe")
    print("=" * 72)
    print("Connecting to live background daemon stream...\n")

    initial_stats = send_ipc_command("PROBE")
    if "telemetry" not in initial_stats:
        print(f"[Error]: {initial_stats.get('message', initial_stats.get('error', 'Cannot connect to daemon'))}")
        return

    telem = initial_stats["telemetry"]
    trigger = telem.get("wake_trigger", "spoken_name")
    vosk_ok = telem.get("vosk_loaded", False)

    print(f"Selected Device:    {telem.get('device_name', 'Unknown')}")
    print(f"Audio Mode:         {telem.get('mode', 'unknown').upper()}")
    print(f"Wake Trigger:       {trigger.upper()} (Vosk Model Loaded: {vosk_ok})")
    print(f"Current Noise:      Ambient RMS {telem.get('ambient_rms')} (Background baseline)")
    print("-" * 72)
    if trigger == "claps":
        print(">>> INSTRUCTION: CLAP TWICE NOW AT YOUR NORMAL DESK DISTANCE <<<")
    else:
        print(">>> INSTRUCTION: SAY \"ADAM\" OR \"ADAM, OPEN NOTEPAD\" AT DESK DISTANCE <<<")
    print("-" * 72)

    start = time.time()
    last_event = ""
    while time.time() - start < duration_seconds:
        time.sleep(0.3)
        res = send_ipc_command("PROBE")
        if "telemetry" in res:
            t = res["telemetry"]
            fc = t.get("frame_count", 0)
            cur_peak = t.get("current_peak", 0)
            amb = t.get("ambient_rms", 0)
            reason = t.get("last_rejection_reason", "")
            evt = t.get("last_event_label", "")
            heard = t.get("last_heard_text", "")

            status_note = ""
            if evt == "WAKE_ONLY_CONFIRMED":
                status_note = "[WAKE 'ADAM' CONFIRMED -> 'Yes, sir?']"
            elif evt == "WAKE_COMMAND_CONFIRMED":
                status_note = f"[ONE-BREATH COMMAND CONFIRMED -> '{heard}']"
            elif evt == "WAKE_IGNORED":
                status_note = f"[IGNORED (Non-starting phrase): '{heard}']"
            elif evt == "CLAP_2_CONFIRMED":
                status_note = f"[WAKE CONFIRMED! delta={t.get('last_interval_ms', 0):.0f}ms]"

            line = f"Frames: {fc:<6} | Ambient: {amb:<5.1f} | Peak: {cur_peak:<6.0f} | {reason}"
            if heard and heard not in line:
                line += f" (Heard: '{heard}')"
            if status_note and status_note not in line:
                line += f"  ==> {status_note}"
            print(line)

            if evt == "WAKE_ONLY_CONFIRMED" and last_event != "WAKE_ONLY_CONFIRMED":
                print("\n>>> SUCCESS: SPOKEN WAKE WORD 'ADAM' CONFIRMED! REPLIED 'Yes, sir?' <<<\n")
            elif evt == "WAKE_COMMAND_CONFIRMED" and last_event != "WAKE_COMMAND_CONFIRMED":
                print(f"\n>>> SUCCESS: ONE-BREATH COMMAND CONFIRMED! EXECUTING '{heard}' <<<\n")
            last_event = evt

    print("-" * 72)
    print("Probe completed. No raw audio was stored. Stream checks verified.")
    print("=" * 72)


def update_env_setting(key: str, value: str):
    import re
    from pathlib import Path
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        content = env_path.read_text(encoding="utf-8")
        pattern = re.compile(rf"^{key}=.*$", re.MULTILINE)
        if pattern.search(content):
            content = pattern.sub(f"{key}={value}", content)
        else:
            content += f"\n{key}={value}\n"
        env_path.write_text(content, encoding="utf-8")


def main():
    if len(sys.argv) < 2:
        print("Usage: python adam_ctl.py [status | probe | diag [clear|on|off] | mute | unmute | sleep | wake | ask <query> | test-voice [guy|ryan] [1|2] | set-voice <guy|ryan|elevenlabs|david> | quit]")
        sys.exit(1)

    cmd = sys.argv[1].lower()

    if cmd == "status":
        res = send_ipc_command("STATUS")
        if "error" in res:
            print(f"[Status]: {res.get('message', res['error'])}")
        else:
            print_status(res)

    elif cmd == "probe":
        duration = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].replace('.', '', 1).isdigit() else 12.0
        run_live_probe(duration)

    elif cmd in ("diag", "diagnostics", "trace"):
        sub = " ".join(sys.argv[2:]).strip()
        res = send_ipc_command(f"DIAG {sub}".strip())
        if "error" in res:
            print(f"[Diag]: {res.get('message', res['error'])}")
        elif "message" in res:
            print(f"[Diag]: {res['message']}")
        else:
            print_diagnostics(res)

    elif cmd == "mute":
        res = send_ipc_command("MUTE")
        print(res.get("message", res.get("error")))

    elif cmd == "unmute":
        res = send_ipc_command("UNMUTE")
        print(res.get("message", res.get("error")))

    elif cmd == "sleep":
        res = send_ipc_command("SLEEP")
        print(res.get("message", res.get("error")))

    elif cmd == "wake":
        res = send_ipc_command("WAKE")
        print(res.get("message", res.get("error")))

    elif cmd == "ask":
        if len(sys.argv) < 3:
            print("Please specify question. Example: python adam_ctl.py ask \"What is 25 times 4?\"")
            sys.exit(1)
        question = " ".join(sys.argv[2:])
        res = send_ipc_command(f"ASK {question}")
        if "response" in res:
            print(f"[Adam]: {res['response']}")
        else:
            print(res.get("message", res.get("error")))

    elif cmd in ("test-voice", "sample-voice"):
        vkey = sys.argv[2].lower() if len(sys.argv) > 2 else "guy"
        sidx = int(sys.argv[3]) - 1 if len(sys.argv) > 3 and sys.argv[3].isdigit() else 0
        res = send_ipc_command(f"VOICE_SAMPLE {vkey} {sidx}")
        print(res.get("message", res.get("error")))

    elif cmd in ("set-voice", "voice"):
        if len(sys.argv) < 3:
            res = send_ipc_command("STATUS")
            print("Active Voice:", res.get("active_voice", "N/A"))
        else:
            choice = sys.argv[2].lower()
            if choice == "guy":
                update_env_setting("ACTIVE_TTS_PROVIDER", "edge_tts")
                update_env_setting("EDGE_TTS_VOICE", "en-US-GuyNeural")
                res = send_ipc_command("VOICE guy")
            elif choice == "ryan":
                update_env_setting("ACTIVE_TTS_PROVIDER", "edge_tts")
                update_env_setting("EDGE_TTS_VOICE", "en-GB-RyanNeural")
                res = send_ipc_command("VOICE ryan")
            elif choice in ("elevenlabs", "alexander"):
                update_env_setting("ACTIVE_TTS_PROVIDER", "elevenlabs")
                res = send_ipc_command("VOICE elevenlabs")
            elif choice in ("david", "windows_tts", "windows_sapi"):
                update_env_setting("ACTIVE_TTS_PROVIDER", "windows_tts")
                res = send_ipc_command("VOICE windows_tts")
            else:
                res = send_ipc_command(f"VOICE {choice}")

            print("[Voice Updated]:", res.get("active_voice", res.get("error")))

    elif cmd == "quit":
        res = send_ipc_command("QUIT")
        print(res.get("message", res.get("error")))

    else:
        print(f"Unknown command: {cmd}")
        print("Valid commands: status, probe [sec], diag [clear|on|off], mute, unmute, sleep, wake, ask <text>, test-voice <guy|ryan> [1|2], set-voice <guy|ryan|elevenlabs|david>, quit")


if __name__ == "__main__":
    main()
