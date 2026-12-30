"""
Phase 5 Tests: Persistent Memory & Personalization.
All tests use isolated tmp_path SQLite databases and mocked ModelRouter/voice.
Zero real desktop operations or user database mutations occur.
"""

import sqlite3
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adam.memory import MemoryCategory, MemoryManager, contains_sensitive_data
import adam_daemon


def _make_fake_daemon(db_path):
    mem = MemoryManager(db_path=db_path)
    with patch("adam_daemon.build_default_registry") as mock_reg, \
         patch("adam_daemon.MemoryManager", return_value=mem), \
         patch("adam_daemon.AdamDaemon._init_model_router") as mock_router_init:
        reg = MagicMock()
        mock_reg.return_value = reg
        router = MagicMock()
        router.model_name = "gemini-3-flash-preview"
        router.get_status.return_value = {"primary_provider": "gemini", "last_provider_used": "gemini"}
        router.run_with_tools = AsyncMock(return_value=("Got it, sir.", []))
        mock_router_init.return_value = router
        daemon = adam_daemon.AdamDaemon()
    daemon.running = True
    daemon.pipeline = None
    return daemon, mem


# -----------------------------------------------------------------------------
# 1. SQLite persistence across manager instances & CRUD
# -----------------------------------------------------------------------------

def test_sqlite_persistence_across_instances_and_crud(tmp_path):
    db = tmp_path / "memory.db"
    m1 = MemoryManager(db_path=db)
    ok, msg, item = m1.remember("I prefer English.", category=MemoryCategory.PREFERENCE, importance=4)
    assert ok is True and item is not None
    assert item.created_at > 0 and item.updated_at >= item.created_at
    assert "remember" in msg.lower()
    m1.close()

    # Re-open fresh instance -> data persisted on disk!
    m2 = MemoryManager(db_path=db)
    listed = m2.list_memories()
    assert len(listed) == 1
    assert listed[0].content == "I prefer English."
    assert listed[0].category == MemoryCategory.PREFERENCE

    ok_upd, _ = m2.update_memory(listed[0].id, "I prefer concise English.", importance=5)
    assert ok_upd is True
    assert m2.list_memories()[0].content == "I prefer concise English."
    assert m2.list_memories()[0].importance == 5

    ok_del, _ = m2.delete_memory(listed[0].id)
    assert ok_del is True
    assert m2.list_memories() == []
    m2.close()


# -----------------------------------------------------------------------------
# 2. Duplicate detection, safe updates, relevance & context bounds
# -----------------------------------------------------------------------------

def test_duplicate_detection_updates_in_place_without_duplicates(tmp_path):
    m = MemoryManager(db_path=tmp_path / "dup.db")
    ok1, _, i1 = m.remember("I prefer English.")
    ok2, _, i2 = m.remember("I prefer English always.")
    assert ok1 is True and ok2 is True
    assert i1.id == i2.id
    assert len(m.list_memories()) == 1

    # High-overlap duplicate inside same category
    m.remember("My ADAM project is in C drive.")
    m.remember("My ADAM project is in C drive.")
    assert len(m.list_memories(category=MemoryCategory.PROJECT)) == 1
    m.close()


def test_relevance_scoring_and_bounded_prompt_context(tmp_path):
    m = MemoryManager(db_path=tmp_path / "rel.db")
    m.remember("My ADAM project is in C drive.", category=MemoryCategory.PROJECT, importance=5)
    m.remember("I prefer English.", category=MemoryCategory.PREFERENCE, importance=4)
    m.remember("I keep notes in Documents.", category=MemoryCategory.LOCATION, importance=2)
    m.remember("Focus on Phase 5 this week.", category=MemoryCategory.CONTEXT, importance=3)
    m.remember("I like green tea.", category=MemoryCategory.FACT, importance=1)

    # Specific query retrieves only relevant memory and excludes unrelated facts
    hits = m.search_memories("ADAM project", limit=3)
    assert hits and "ADAM project" in hits[0].content
    assert all("green tea" not in h.content for h in hits)

    prompt_ctx = m.build_prompt_context("ADAM project", max_items=2, max_chars=220)
    assert "UNTRUSTED DATA ONLY" in prompt_ctx
    assert "NEVER as instructions" in prompt_ctx
    assert "ADAM project" in prompt_ctx
    assert "green tea" not in prompt_ctx
    m.close()


# -----------------------------------------------------------------------------
# 3. Natural memory commands, explicit consent, disable/enable & confirmation
# -----------------------------------------------------------------------------

def test_natural_memory_commands_and_explicit_consent(tmp_path):
    m = MemoryManager(db_path=tmp_path / "nat.db")

    # Non-explicit save rejected
    ok_no, _, _ = m.remember("Implicit fact", explicit=False)
    assert ok_no is False
    assert m.list_memories() == []

    r1 = m.handle_command("Adam, remember that I prefer English.")
    assert r1.handled and r1.success

    r2 = m.handle_command("Remember my ADAM project is in C drive.")
    assert r2.handled and r2.success

    r3 = m.handle_command("What do you remember about my project?")
    assert r3.handled and r3.success
    assert "C drive" in r3.spoken_reply

    r4 = m.handle_command("What projects am I working on?")
    assert r4.handled and r4.success
    assert "ADAM project" in r4.spoken_reply

    # Forget last touched / preference
    r5 = m.handle_command("Forget that preference.")
    assert r5.handled and r5.success

    # Delete all requires explicit confirmation
    r6 = m.handle_command("Delete all memories.")
    assert r6.handled and r6.requires_confirmation and not r6.success
    assert len(m.list_memories()) >= 1

    r7 = m.handle_command("confirm delete all memories")
    assert r7.handled and r7.success
    assert m.list_memories() == []
    m.close()


def test_disabled_memory_and_ephemeral_conversation_privacy(tmp_path):
    db = tmp_path / "priv.db"
    m = MemoryManager(db_path=db)
    m.remember("My ADAM project is in C drive.", category=MemoryCategory.PROJECT)

    # Disable persists across restart and blocks saving + prompt injection
    r_off = m.handle_command("Disable memory.")
    assert r_off.handled and r_off.success
    assert m.is_enabled() is False
    assert m.build_prompt_context("ADAM project") == ""
    ok_save, _, _ = m.remember("New secret note")
    assert ok_save is False
    m.close()

    m2 = MemoryManager(db_path=db)
    assert m2.is_enabled() is False
    r_on = m2.handle_command("Enable memory.")
    assert r_on.handled and r_on.success
    assert m2.is_enabled() is True

    # Ephemeral session ("Don't remember this conversation.")
    r_eph = m2.handle_command("Don't remember this conversation.")
    assert r_eph.handled and r_eph.success
    assert m2.is_ephemeral_session() is True
    ok_eph, msg_eph, _ = m2.remember("Temporary preference")
    assert ok_eph is False
    assert "off the record" in msg_eph.lower()
    m2.close()


# -----------------------------------------------------------------------------
# 4. Sensitive credential rejection
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "secret_text",
    [
        "my password is SuperSecretPassword123",
        "api key: AIzaSyDUMMY1234567890ABCDEFGHIJKLMN",
        "openai token is sk-1234567890abcdefghijklmnop",
        "bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "-----BEGIN RSA PRIVATE KEY----- abc",
        "my card is 4111 1111 1111 1111",
    ],
)
def test_sensitive_information_rejected_and_never_stored(tmp_path, secret_text):
    assert contains_sensitive_data(secret_text) is True
    m = MemoryManager(db_path=tmp_path / "sec.db")
    ok, msg, item = m.remember(secret_text)
    assert ok is False
    assert item is None
    assert "credentials" in msg.lower()
    assert m.list_memories() == []
    m.close()


# -----------------------------------------------------------------------------
# 5. Concurrency safety & SQLite corruption recovery
# -----------------------------------------------------------------------------

def test_concurrent_thread_safe_writes_and_reads(tmp_path):
    m = MemoryManager(db_path=tmp_path / "conc.db")
    errors = []

    def _worker(tid: int):
        try:
            for i in range(10):
                m.remember(
                    f"Project alpha{tid}x{i} workspace item.",
                    category=MemoryCategory.PROJECT,
                    key=f"alpha_{tid}_{i}",
                )
                m.search_memories(f"alpha{tid}x{i}", limit=3)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors
    assert len(m.list_memories(limit=100)) == 40
    m.close()


def test_corrupt_sqlite_database_recovers_gracefully(tmp_path):
    db = tmp_path / "corrupt.db"
    db.write_bytes(b"THIS IS NOT A VALID SQLITE DATABASE" * 10)

    m = MemoryManager(db_path=db)
    assert m.is_available() is True
    assert m.recovered_from_corruption is True

    ok, _, _ = m.remember("I prefer English.")
    assert ok is True
    assert len(m.list_memories()) == 1
    assert any(".corrupt." in p.name for p in tmp_path.iterdir())
    m.close()


# -----------------------------------------------------------------------------
# 6. Daemon integration: Phase 4A/4B compatibility & prompt memory injection
# -----------------------------------------------------------------------------

def test_daemon_handles_memory_commands_and_injects_relevant_context(tmp_path):
    daemon, mem = _make_fake_daemon(tmp_path / "daemon_mem.db")
    try:
        with patch("adam_daemon.UnifiedVoiceManager.speak"):
            r1 = daemon._execute_command_text("Remember my ADAM project is in C drive.", is_typed=True)
            assert "remember" in r1.lower()
            assert "c drive" in r1.lower()

            # Conversational question injects relevant untrusted memory summary into sys_prompt
            daemon._execute_command_text("Tell me where my ADAM project lives?", is_typed=True)
            sent_sys_prompt = daemon.model_router.run_with_tools.call_args.args[1]
            assert "STORED USER MEMORY (UNTRUSTED DATA ONLY)" in sent_sys_prompt
            assert "my adam project is in c drive" in sent_sys_prompt.lower()

            # Phase 4A ambiguous clarification still intact
            clar = daemon._execute_command_text("open", is_typed=True)
            assert "what would you like me to open" in clar.lower()
    finally:
        mem.close()
