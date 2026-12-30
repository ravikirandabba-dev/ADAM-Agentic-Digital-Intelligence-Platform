"""
Phase 6 & 7 Tests: Productivity & Automation + Developer Intelligence.
All SQLite stores, project folders, file operations, and subprocess calls
use isolated tmp_path fixtures or mocks. Zero real user files or apps are touched.
"""

from datetime import datetime, timedelta, timezone
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adam.developer import DeveloperAssistant
from adam.productivity import ProductivityManager, parse_natural_time
import adam_daemon


class _FakeCancelToken:
    def __init__(self, cancelled: bool = False):
        self._cancelled = cancelled

    def cancel(self):
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled


# =============================================================================
# PART A — Phase 6: Reminders, Daily Planner, File Organization
# =============================================================================

def test_parse_natural_time_expressions():
    tz = timezone(timedelta(hours=5, minutes=30))
    ref = datetime(2026, 12, 30, 14, 0, 0, tzinfo=tz)

    dt_rel = parse_natural_time("in 15 minutes", now=ref)
    assert dt_rel is not None and dt_rel.hour == 14 and dt_rel.minute == 15

    dt_pm = parse_natural_time("at 7 PM", now=ref)
    assert dt_pm is not None and dt_pm.day == 30 and dt_pm.hour == 19 and dt_pm.minute == 0

    dt_past_wraps = parse_natural_time("at 9 AM", now=ref)
    assert dt_past_wraps is not None and dt_past_wraps.day == 31 and dt_past_wraps.hour == 9

    dt_tmr = parse_natural_time("tomorrow at 9 AM", now=ref)
    assert dt_tmr is not None and dt_tmr.day == 31 and dt_tmr.hour == 9

    assert parse_natural_time("not a time", now=ref) is None


def test_reminder_persistence_due_firing_duplicate_prevention_and_missed_recovery(tmp_path):
    db = tmp_path / "prod.db"
    clock = {"t": 1000.0}
    fired_msgs = []

    pm1 = ProductivityManager(db_path=db, notify_fn=fired_msgs.append, time_fn=lambda: clock["t"])
    ok, msg, rec = pm1.create_reminder("study", 1100.0)
    assert ok is True and rec is not None
    # Duplicate pending reminder within 60s returns existing without duplicating row
    pm1.create_reminder("study", 1120.0)
    assert len(pm1.list_reminders()) == 1
    pm1.stop()

    # Restart instance -> pending reminder recovered from SQLite and fires ONCE
    pm2 = ProductivityManager(db_path=db, notify_fn=fired_msgs.append, time_fn=lambda: clock["t"])
    assert len(pm2.list_reminders()) == 1
    clock["t"] = 1105.0
    fired1 = pm2.process_due_reminders()
    fired2 = pm2.process_due_reminders()
    assert len(fired1) == 1
    assert fired2 == []
    assert len(fired_msgs) == 1
    assert "study" in fired_msgs[0].lower()

    # Create another reminder that elapses while offline -> marked missed honestly!
    pm2.create_reminder("check emails", 1200.0)
    pm2.stop()

    clock["t"] = 2000.0
    pm3 = ProductivityManager(db_path=db, notify_fn=fired_msgs.append, time_fn=lambda: clock["t"])
    missed = pm3.recover_missed_reminders(grace_seconds=120.0)
    notices = pm3.pop_missed_notices()
    assert len(missed) == 1
    assert notices and "missed 1 reminder" in notices[0].lower()
    assert "check emails" in notices[0].lower()
    pm3.stop()


def test_reminder_update_cancel_and_natural_commands(tmp_path):
    pm = ProductivityManager(db_path=tmp_path / "rem.db")
    r_add = pm.handle_command("Remind me in 20 minutes to stretch.")
    assert r_add.handled and r_add.success
    rid = r_add.data["id"]

    ok_upd, _ = pm.update_reminder(rid, title="drink water")
    assert ok_upd is True

    r_list = pm.handle_command("What reminders do I have?")
    assert r_list.handled and "drink water" in r_list.spoken_reply.lower()

    r_cancel = pm.handle_command("Cancel reminder drink water")
    assert r_cancel.handled and r_cancel.success
    assert pm.list_reminders() == []
    pm.stop()


def test_daily_planner_crud_and_summary(tmp_path):
    pm = ProductivityManager(db_path=tmp_path / "tasks.db")
    ok, _, t1 = pm.add_task("Prepare slides", priority="high", deadline="5 PM")
    assert ok is True
    pm.add_task("Read notes", priority="low")

    ok_edit, _ = pm.edit_task(t1["id"], title="Prepare final slides", priority="high")
    assert ok_edit is True

    summary = pm.summarize_pending_tasks()
    assert "2 pending tasks" in summary.lower()
    assert "prepare final slides" in summary.lower()

    r_done = pm.handle_command("Complete task prepare final slides")
    assert r_done.handled and r_done.success
    assert len(pm.list_tasks(include_completed=False)) == 1

    r_rm = pm.handle_command("Remove task read notes")
    assert r_rm.handled and r_rm.success
    assert pm.list_tasks(include_completed=False) == []
    pm.stop()


def test_file_organization_preview_confirm_no_overwrite_and_rollback(tmp_path):
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    f_pdf = downloads / "report.pdf"
    f_pdf.write_text("pdf", encoding="utf-8")
    f_img = downloads / "photo.png"
    f_img.write_text("png", encoding="utf-8")
    f_exe = downloads / "installer.exe"
    f_exe.write_text("blocked", encoding="utf-8")
    # Pre-existing file at destination MUST NOT be overwritten
    docs_dir = downloads / "Documents"
    docs_dir.mkdir()
    existing = docs_dir / "existing.pdf"
    existing.write_text("original", encoding="utf-8")
    collision = downloads / "existing.pdf"
    collision.write_text("new", encoding="utf-8")

    pm = ProductivityManager(db_path=tmp_path / "org.db")
    with patch("adam.productivity.PermissionsManager.get_allowed_directories", return_value=[downloads]), \
         patch("adam.productivity.PermissionsManager.check_grant", return_value=(True, "ok", "")):
        ok_prev, msg_prev, moves = pm.preview_organize_folder("downloads")
        assert ok_prev is True and moves is not None
        assert len(moves) == 2  # pdf + png; exe excluded; existing.pdf skipped!
        assert f_pdf.exists() and f_img.exists()  # Nothing moved before confirmation

        # Unconfirmed apply refused
        ok_no, _ = pm.apply_organize_plan(confirmed=False)
        assert ok_no is False
        assert f_pdf.exists()

        # Confirmed apply moves safely without overwriting existing.pdf or touching .exe
        ok_yes, msg_yes = pm.apply_organize_plan(confirmed=True)
        assert ok_yes is True
        assert (downloads / "Documents" / "report.pdf").exists()
        assert (downloads / "Images" / "photo.png").exists()
        assert f_exe.exists()
        assert existing.read_text(encoding="utf-8") == "original"
        assert collision.exists()

        # Rollback / undo restores files safely
        ok_undo, msg_undo = pm.undo_last_organize()
        assert ok_undo is True
        assert f_pdf.exists() and f_img.exists()
    pm.stop()


# =============================================================================
# PART B — Phase 7: Developer Assistant
# =============================================================================

def test_project_inspection_excludes_sensitive_and_dependency_dirs(tmp_path):
    (tmp_path / "app.py").write_text("def hello():\n    return 'hi'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo", encoding="utf-8")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=SECRET", encoding="utf-8")
    (tmp_path / "credentials.json").write_text("{}", encoding="utf-8")
    (tmp_path / "private.pem").write_text("KEY", encoding="utf-8")
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "pkg.py").write_text("x=1", encoding="utf-8")
    nm = tmp_path / "node_modules"
    nm.mkdir()
    (nm / "index.js").write_text("module.exports={}", encoding="utf-8")

    dev = DeveloperAssistant(project_root=tmp_path)
    ok, spoken, data = dev.inspect_project()
    assert ok is True
    assert "app.py" in data["files"]
    assert "README.md" in data["files"]
    assert not any(".env" in f or "credentials" in f or ".pem" in f or ".venv" in f or "node_modules" in f for f in data["files"])

    # Direct read of .env refused
    ok_env, _, content = dev.read_source_file(".env")
    assert ok_env is False and content is None


def test_python_ast_analysis_and_syntax_error_detection(tmp_path):
    (tmp_path / "good.py").write_text("class A:\n    def run(self):\n        return 1\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

    dev = DeveloperAssistant(project_root=tmp_path)
    ok_g, msg_g, info_g = dev.analyze_python_file("good.py")
    assert ok_g is True and info_g["syntax_ok"] is True
    assert "A" in info_g["classes"] and "run" in info_g["functions"]

    ok_s, msg_s, errs = dev.scan_python_syntax_errors()
    assert ok_s is True
    assert len(errs) == 1 and errs[0]["file"] == "bad.py"
    assert "syntax error" in msg_s.lower()


def test_restricted_pytest_execution_uses_shell_false_timeout_and_cancel(tmp_path):
    dev = DeveloperAssistant(project_root=tmp_path)

    # Normal success (mocked Popen -> never spawns real pytest)
    ok_proc = MagicMock()
    ok_proc.poll.return_value = 0
    ok_proc.returncode = 0
    ok_proc.communicate.return_value = ("3 passed in 0.1s", "")
    with patch("adam.developer.subprocess.Popen", return_value=ok_proc) as mock_popen:
        ok, msg, data = dev.run_approved_tests()
    assert ok is True
    assert "passed" in msg.lower()
    args, kwargs = mock_popen.call_args
    assert isinstance(args[0], list) and "pytest" in args[0]
    assert kwargs.get("shell") is False

    # Traversal target blocked before Popen
    with patch("adam.developer.subprocess.Popen") as mock_popen:
        ok_bad, _, _ = dev.run_approved_tests("../outside_test.py")
    assert ok_bad is False
    mock_popen.assert_not_called()

    # Cancellation kills process cleanly
    hang_proc = MagicMock()
    hang_proc.poll.return_value = None
    hang_proc.wait.return_value = -1
    tok = _FakeCancelToken(cancelled=True)
    with patch("adam.developer.subprocess.Popen", return_value=hang_proc):
        ok_c, msg_c, data_c = dev.run_approved_tests(cancel_token=tok)
    assert ok_c is False and data_c.get("cancelled") is True
    hang_proc.terminate.assert_called_once()

    # Timeout cleans up process cleanly
    timeout_proc = MagicMock()
    timeout_proc.poll.return_value = None
    timeout_proc.wait.return_value = -1
    with patch("adam.developer.subprocess.Popen", return_value=timeout_proc), \
         patch("adam.developer.time.monotonic", side_effect=[0.0, 5.0]):
        ok_t, msg_t, data_t = dev.run_approved_tests(timeout_seconds=1.0)
    assert ok_t is False and data_t.get("timed_out") is True
    timeout_proc.terminate.assert_called_once()

    # Voice command requires explicit confirmation before running pytest
    r_confirm = dev.handle_command("Run tests")
    assert r_confirm.handled and r_confirm.requires_confirmation and not r_confirm.success


def test_code_editing_preview_confirmation_backup_and_atomic_write(tmp_path):
    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    dev = DeveloperAssistant(project_root=tmp_path)
    ok_prev, msg_prev, diff = dev.preview_file_edit("calc.py", "def add(a, b):\n    return a + b\n")
    assert ok_prev is True and "-    return a - b" in diff and "+    return a + b" in diff
    assert "return a - b" in target.read_text(encoding="utf-8")  # Untouched until confirmed

    # Unconfirmed apply refused
    ok_no, _ = dev.apply_pending_edit(confirmed=False)
    assert ok_no is False
    assert "return a - b" in target.read_text(encoding="utf-8")

    # Confirmed apply writes atomically and preserves backup
    ok_yes, msg_yes = dev.apply_pending_edit(confirmed=True)
    assert ok_yes is True
    assert "return a + b" in target.read_text(encoding="utf-8")
    backups = list(tmp_path.glob("calc.py.bak.*"))
    assert len(backups) == 1
    assert "return a - b" in backups[0].read_text(encoding="utf-8")

    # Sensitive file editing strictly refused
    ok_sec, _, _ = dev.preview_file_edit(".env", "HACKED=1")
    assert ok_sec is False


def test_git_readonly_safe_and_write_actions_require_confirmation(tmp_path):
    dev = DeveloperAssistant(project_root=tmp_path)
    fake_proc = subprocess.CompletedProcess(["git", "status", "--short"], 0, stdout=" M app.py\n", stderr="")
    with patch("adam.developer.shutil.which", return_value="git"), \
         patch("adam.developer.subprocess.run", return_value=fake_proc) as mock_run:
        r_stat = dev.handle_command("git status")
    assert r_stat.handled and r_stat.success
    assert "1 modified" in r_stat.spoken_reply.lower()
    assert mock_run.call_args.kwargs.get("shell") is False

    # Write actions blocked pending explicit confirmation
    for cmd in ("git commit -m 'x'", "git push origin main", "git reset --hard", "git clean -fd"):
        r_w = dev.handle_command(cmd)
        assert r_w.handled and r_w.requires_confirmation and not r_w.success


# =============================================================================
# PART C — Daemon integration compatibility (Phases 4A, 4B, 5, 6, 7)
# =============================================================================

def test_daemon_routes_productivity_and_developer_commands_cleanly(tmp_path):
    pm = ProductivityManager(db_path=tmp_path / "d_prod.db")
    dev = DeveloperAssistant(project_root=tmp_path)
    (tmp_path / "sample.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    with patch("adam_daemon.build_default_registry") as mock_reg, \
         patch("adam_daemon.ProductivityManager", return_value=pm), \
         patch("adam_daemon.DeveloperAssistant", return_value=dev), \
         patch("adam_daemon.AdamDaemon._init_model_router") as mock_router_init:
        mock_reg.return_value = MagicMock()
        router = MagicMock()
        router.model_name = "gemini-3-flash-preview"
        router.get_status.return_value = {"primary_provider": "gemini", "last_provider_used": "gemini"}
        router.run_with_tools = AsyncMock(return_value=("sample.py defines a greet function, sir.", []))
        mock_router_init.return_value = router
        daemon = adam_daemon.AdamDaemon()

    try:
        daemon.running = True
        daemon.pipeline = None
        with patch("adam_daemon.UnifiedVoiceManager.speak"):
            r_rem = daemon._execute_command_text("Remind me in 15 minutes to review PR", is_typed=True)
            assert "remind you" in r_rem.lower()

            r_dev = daemon._execute_command_text("Explain python file sample.py", is_typed=True)
            assert "greet" in r_dev.lower()

            # Phase 4A clarification still intact
            r_amb = daemon._execute_command_text("open", is_typed=True)
            assert "what would you like me to open" in r_amb.lower()
    finally:
        pm.stop()
        daemon.memory.close()
