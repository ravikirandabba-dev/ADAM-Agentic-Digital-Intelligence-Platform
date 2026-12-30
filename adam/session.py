"""
Conversation State and Lifecycle Management for ADAM.
Tracks conversation states (idle, listening, transcribing, thinking, speaking, error),
maintains active turn tokens, and records end-to-end timing metrics.
"""

import time
import uuid
from enum import Enum
from typing import Dict, Any, List, Optional
from adam.voice import CancellationToken


class AssistantState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"


class TupleTurn:
    def __init__(self, turn_id: str, token: CancellationToken):
        self.turn_id = turn_id
        self.token = token


class ConversationManager:
    def __init__(self):
        self.state: AssistantState = AssistantState.IDLE
        self.history: List[Dict[str, str]] = []
        self.active_turn_id: Optional[str] = None
        self.active_cancel_token: Optional[CancellationToken] = None
        self.timing_metrics: Dict[str, Dict[str, float]] = {}
        self.last_error: Optional[str] = None

    def set_state(self, new_state: AssistantState, error_msg: Optional[str] = None):
        self.state = new_state
        if new_state == AssistantState.ERROR and error_msg:
            self.last_error = error_msg
        elif new_state != AssistantState.ERROR:
            self.last_error = None

    def create_turn(self) -> TupleTurn:
        """
        Cancels any prior active turn and begins a fresh one.
        Ensures old buffered audio or late tokens are rejected.
        """
        self.cancel_active_turn()

        turn_id = str(uuid.uuid4())[:8]
        token = CancellationToken()
        self.active_turn_id = turn_id
        self.active_cancel_token = token
        self.timing_metrics[turn_id] = {
            "start_time": time.time(),
            "transcription_ms": 0.0,
            "model_ms": 0.0,
            "first_audio_ms": 0.0
        }
        return TupleTurn(turn_id=turn_id, token=token)

    def cancel_active_turn(self):
        """Immediately signals cancellation on active token and reverts to IDLE."""
        if self.active_cancel_token:
            self.active_cancel_token.cancel()
        self.active_turn_id = None
        self.active_cancel_token = None
        self.set_state(AssistantState.IDLE)

    def is_current_turn(self, turn_id: str) -> bool:
        """Checks if a given turn_id is still the active, non-cancelled turn."""
        if self.active_turn_id != turn_id:
            return False
        if self.active_cancel_token and self.active_cancel_token.is_cancelled:
            return False
        return True

    def mark_metric(self, turn_id: str, metric_name: str, duration_ms: float):
        if turn_id in self.timing_metrics:
            self.timing_metrics[turn_id][metric_name] = round(duration_ms, 1)

    def get_metrics(self, turn_id: str) -> Dict[str, float]:
        return self.timing_metrics.get(turn_id, {})

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str):
        self.history.append({"role": "assistant", "content": content})

    def get_context_messages(self, limit: int = 12) -> List[Dict[str, str]]:
        return self.history[-limit:]

    def clear(self):
        self.cancel_active_turn()
        self.history.clear()
        self.timing_metrics.clear()
        self.last_error = None
