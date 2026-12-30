import pytest
from adam.session import ConversationManager, AssistantState


def test_initial_session_state():
    session = ConversationManager()
    assert session.state == AssistantState.IDLE
    assert session.active_turn_id is None
    assert session.active_cancel_token is None


def test_turn_creation_and_rejection_of_stale_turn():
    session = ConversationManager()
    
    # Start Turn 1
    turn1 = session.create_turn()
    turn1_id = turn1.turn_id
    assert session.is_current_turn(turn1_id) is True

    # Start Turn 2 (supersedes Turn 1)
    turn2 = session.create_turn()
    turn2_id = turn2.turn_id
    assert turn1_id != turn2_id

    # Stale response rejection: Turn 1 must now be rejected!
    assert session.is_current_turn(turn1_id) is False
    # Turn 1 token must be marked cancelled
    assert turn1.token.is_cancelled is True
    # Turn 2 is active
    assert session.is_current_turn(turn2_id) is True


def test_cancel_active_turn():
    session = ConversationManager()
    turn = session.create_turn()
    turn_id = turn.turn_id

    session.set_state(AssistantState.SPEAKING)
    assert session.state == AssistantState.SPEAKING

    # Cancel
    session.cancel_active_turn()

    # Must revert to IDLE
    assert session.state == AssistantState.IDLE
    # Token must be cancelled
    assert turn.token.is_cancelled is True
    # Late incoming chunks must be rejected
    assert session.is_current_turn(turn_id) is False


def test_metrics_recording():
    session = ConversationManager()
    turn = session.create_turn()
    turn_id = turn.turn_id

    session.mark_metric(turn_id, "transcription_ms", 145.2)
    session.mark_metric(turn_id, "model_ms", 320.0)
    session.mark_metric(turn_id, "first_audio_ms", 410.5)

    metrics = session.get_metrics(turn_id)
    assert metrics["transcription_ms"] == 145.2
    assert metrics["model_ms"] == 320.0
    assert metrics["first_audio_ms"] == 410.5
