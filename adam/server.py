"""
FastAPI Server and WebSocket Gateway for ADAM.
Provides REST endpoints and real-time duplex WebSocket for voice and conversation.
"""

import os
import time
import base64
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from adam.config import Settings
from adam.identity import IdentityManager
from adam.voice import ElevenLabsVoiceEngine, TEST_GREETING, CancellationToken
from adam.models import get_model_adapter
from adam.skills_engine import SkillsRegistry
from adam.session import ConversationManager, AssistantState

# Base paths
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

app = FastAPI(title="ADAM Desktop Assistant", version="1.0.0")
session = ConversationManager()


class SkillRunRequest(BaseModel):
    skill_id: str
    params: Dict[str, Any]


# -----------------------------------------------------------------------------
# REST Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/status")
async def get_status():
    """Returns safe runtime status without exposing secrets."""
    Settings.reload()
    status = Settings.get_safe_status()
    status["assistant_state"] = session.state
    status["history_count"] = len(session.history)
    return status


@app.post("/api/voice/verify")
async def verify_voice():
    """Checks ElevenLabs voice credentials and access to Alexander Kensington."""
    Settings.reload()
    success, details = await ElevenLabsVoiceEngine.verify_voice_access()
    return {"success": success, "details": details}


@app.get("/api/voice/test_audio")
async def get_test_audio():
    """Generates audio bytes for Alexander Kensington's isolated test greeting."""
    Settings.reload()
    success, audio_bytes, msg = await ElevenLabsVoiceEngine.synthesize_test_greeting()
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return Response(content=audio_bytes, media_type="audio/mpeg")


@app.get("/api/skills/list")
async def list_skills():
    """Lists registered modular skills."""
    return {"skills": SkillsRegistry.list_skills()}


@app.post("/api/skills/run")
async def run_skill(req: SkillRunRequest):
    """Executes a modular skill with provided parameters."""
    result = await SkillsRegistry.run_skill(req.skill_id, req.params)
    return result


@app.post("/api/conversation/cancel")
async def cancel_conversation():
    """Emergency Stop: Cancels active generation and resets state."""
    session.cancel_active_turn()
    return {"status": "cancelled", "state": session.state}


# -----------------------------------------------------------------------------
# WebSocket for Real-Time Voice and Conversation Pipeline
# -----------------------------------------------------------------------------

@app.websocket("/ws/conversation")
async def conversation_websocket(websocket: WebSocket):
    await websocket.accept()
    Settings.reload()

    # Send initial status
    await websocket.send_json({
        "type": "init",
        "status": Settings.get_safe_status(),
        "state": session.state
    })

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            # -----------------------------------------------------------------
            # 1. Stop / Interruption Signal
            # -----------------------------------------------------------------
            if msg_type == "stop":
                active_id = session.active_turn_id
                session.cancel_active_turn()
                await websocket.send_json({
                    "type": "cancelled",
                    "turn_id": active_id,
                    "state": AssistantState.IDLE
                })
                continue

            # -----------------------------------------------------------------
            # 2. Isolated Voice Test Request
            # -----------------------------------------------------------------
            elif msg_type == "voice_test":
                turn = session.create_turn()
                turn_id = turn.turn_id
                cancel_token = turn.token

                await websocket.send_json({
                    "type": "state_change",
                    "state": AssistantState.SPEAKING,
                    "turn_id": turn_id
                })

                t_start = time.time()
                first_audio_sent = False

                try:
                    # Stream the exact Alexander greeting
                    async for chunk in ElevenLabsVoiceEngine.stream_speech(
                        TEST_GREETING, turn_id=turn_id, cancel_token=cancel_token
                    ):
                        if not session.is_current_turn(turn_id):
                            break

                        if not first_audio_sent:
                            first_audio_ms = (time.time() - t_start) * 1000
                            session.mark_metric(turn_id, "first_audio_ms", first_audio_ms)
                            first_audio_sent = True

                        b64_chunk = base64.b64encode(chunk).decode("utf-8")
                        await websocket.send_json({
                            "type": "audio_chunk",
                            "turn_id": turn_id,
                            "chunk": b64_chunk
                        })

                    if session.is_current_turn(turn_id):
                        session.set_state(AssistantState.IDLE)
                        await websocket.send_json({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "text": TEST_GREETING,
                            "metrics": session.get_metrics(turn_id),
                            "state": AssistantState.IDLE
                        })
                except Exception as e:
                    session.set_state(AssistantState.ERROR, str(e))
                    await websocket.send_json({
                        "type": "error",
                        "turn_id": turn_id,
                        "message": str(e),
                        "state": AssistantState.ERROR
                    })
                continue

            # -----------------------------------------------------------------
            # 3. User Message (Typed or Transcribed)
            # -----------------------------------------------------------------
            elif msg_type in ("user_text", "voice_transcription"):
                user_text = data.get("text", "").strip()
                transcription_ms = float(data.get("duration_ms", 0.0))

                if not user_text:
                    continue

                turn = session.create_turn()
                turn_id = turn.turn_id
                cancel_token = turn.token

                # Record transcription timing if came from voice
                if transcription_ms > 0:
                    session.mark_metric(turn_id, "transcription_ms", transcription_ms)

                session.add_user_message(user_text)

                # Check if this matches a registered skill trigger (e.g., daily planner)
                is_daily_plan_intent = any(
                    trigger in user_text.lower()
                    for trigger in ["plan my day", "daily plan", "schedule my day", "turn these notes into a plan", "make a plan"]
                )

                # Broadcast THINKING state
                session.set_state(AssistantState.THINKING)
                await websocket.send_json({
                    "type": "state_change",
                    "state": AssistantState.THINKING,
                    "turn_id": turn_id,
                    "user_text": user_text
                })

                t_think_start = time.time()
                full_response_text = ""
                spoken_response_text = ""

                # Skill Execution Path
                if is_daily_plan_intent:
                    skill_res = await SkillsRegistry.run_skill("daily_planner", {"notes": user_text})
                    if skill_res.get("success"):
                        full_response_text = skill_res.get("plan_markdown", "")
                        spoken_response_text = skill_res.get("spoken_summary", "")
                    else:
                        full_response_text = f"Error generating plan: {skill_res.get('error')}"
                        spoken_response_text = "I encountered an error organizing that plan, sir."

                    model_duration_ms = (time.time() - t_think_start) * 1000
                    session.mark_metric(turn_id, "model_ms", model_duration_ms)

                    await websocket.send_json({
                        "type": "text_delta",
                        "turn_id": turn_id,
                        "delta": full_response_text
                    })
                else:
                    # Model Provider Execution Path
                    adapter = get_model_adapter()
                    skills_manifest = SkillsRegistry.get_manifests_summary()
                    sys_prompt = IdentityManager.build_system_prompt(skills_manifest)
                    context_msgs = session.get_context_messages()

                    try:
                        async for token in adapter.stream_response(context_msgs, sys_prompt, cancel_token):
                            if not session.is_current_turn(turn_id):
                                break
                            full_response_text += token
                            await websocket.send_json({
                                "type": "text_delta",
                                turn_id: turn_id,
                                "delta": token
                            })

                        model_duration_ms = (time.time() - t_think_start) * 1000
                        session.mark_metric(turn_id, "model_ms", model_duration_ms)
                        spoken_response_text = full_response_text

                    except Exception as model_err:
                        session.set_state(AssistantState.ERROR, str(model_err))
                        await websocket.send_json({
                            "type": "error",
                            "turn_id": turn_id,
                            "message": str(model_err),
                            "state": AssistantState.ERROR
                        })
                        continue

                if not session.is_current_turn(turn_id):
                    continue

                session.add_assistant_message(full_response_text)

                # -------------------------------------------------------------
                # Speech Synthesis Phase (ElevenLabs)
                # -------------------------------------------------------------
                voice_ready, _ = Settings.check_voice_readiness()
                if voice_ready and spoken_response_text:
                    session.set_state(AssistantState.SPEAKING)
                    await websocket.send_json({
                        "type": "state_change",
                        "state": AssistantState.SPEAKING,
                        "turn_id": turn_id
                    })

                    t_audio_start = time.time()
                    first_audio_sent = False

                    # Clean markdown formatting for spoken clarity
                    clean_spoken = spoken_response_text.replace("###", "").replace("**", "").replace("|", " ")
                    # Limit length for spoken turn if excessively long
                    if len(clean_spoken) > 500:
                        clean_spoken = clean_spoken[:500] + "... I've displayed the full details on your screen, sir."

                    try:
                        async for chunk in ElevenLabsVoiceEngine.stream_speech(
                            clean_spoken, turn_id=turn_id, cancel_token=cancel_token
                        ):
                            if not session.is_current_turn(turn_id):
                                break

                            if not first_audio_sent:
                                first_audio_ms = (time.time() - t_audio_start) * 1000
                                session.mark_metric(turn_id, "first_audio_ms", first_audio_ms)
                                first_audio_sent = True

                            b64 = base64.b64encode(chunk).decode("utf-8")
                            await websocket.send_json({
                                "type": "audio_chunk",
                                "turn_id": turn_id,
                                "chunk": b64
                            })
                    except Exception as audio_err:
                        print(f"[SpeechStream] ElevenLabs audio stream error: {audio_err}")

                # Turn Complete
                if session.is_current_turn(turn_id):
                    session.set_state(AssistantState.IDLE)
                    await websocket.send_json({
                        "type": "turn_complete",
                        "turn_id": turn_id,
                        "text": full_response_text,
                        "metrics": session.get_metrics(turn_id),
                        "state": AssistantState.IDLE
                    })

    except WebSocketDisconnect:
        session.cancel_active_turn()
    except Exception as e:
        session.cancel_active_turn()
        print(f"[WebSocket Error] {e}")


# -----------------------------------------------------------------------------
# Static Frontend Serving
# -----------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

@app.get("/")
async def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return Response("ADAM Frontend directory not found.", media_type="text/plain")
