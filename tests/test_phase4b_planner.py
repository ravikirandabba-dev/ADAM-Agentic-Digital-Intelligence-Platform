"""
Phase 4B Tests: Multi-Step Reasoning & Task Planning.
All ToolRegistry executions, ModelRouter calls, and voice outputs are mocked.
Zero real applications are launched and zero real user files are touched.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adam.integrations import build_default_registry
from adam.integrations.results import ToolResult, ToolStatus
from adam.planner import ExecutionPlan, PlanStep, PlanStepStatus, TaskPlanner
import adam_daemon


class _FakeCancelToken:
    def __init__(self, cancelled: bool = False):
        self._cancelled = cancelled

    def cancel(self):
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled


def _make_mock_registry(exec_fn=None):
    """Uses real registered ToolSpecs/metadata, replacing only async execute()."""
    real_reg = build_default_registry()
    wrapper = MagicMock()
    wrapper.get.side_effect = real_reg.get
    wrapper.list_tools.side_effect = real_reg.list_tools
    wrapper.execute = AsyncMock(side_effect=exec_fn) if exec_fn else AsyncMock(
        side_effect=lambda name, args, confirmed=False, cancel_token=None: ToolResult.ok(
            name, f"Completed {name}, sir.", args
        )
    )
    return wrapper


def _make_fake_daemon(registry):
    with patch("adam_daemon.build_default_registry", return_value=registry), \
         patch("adam_daemon.AdamDaemon._init_model_router") as mock_router_init:
        fake_router = MagicMock()
        fake_router.model_name = "qwen3:1.7b"
        fake_router.get_status.return_value = {"primary_provider": "gemini", "last_provider_used": "ollama"}
        fake_router.run_with_tools = AsyncMock(return_value=("Handled via model router, sir.", []))
        mock_router_init.return_value = fake_router
        daemon = adam_daemon.AdamDaemon()
    daemon.running = True
    daemon.pipeline = None
    return daemon


# -----------------------------------------------------------------------------
# 1. Plan building: single-step, multi-step, dependencies, dedup, missing info
# -----------------------------------------------------------------------------

def test_single_step_and_multi_step_independent_plan():
    reg = _make_mock_registry()
    planner = TaskPlanner()

    single = planner.build_plan("Set volume to 40%", reg)
    assert single is not None
    assert len(single.steps) == 1
    assert single.steps[0].tool_name == "set_volume"
    assert single.steps[0].arguments == {"percent": 40}

    multi = planner.build_plan("Open Chrome and set my volume to 40%.", reg)
    assert multi is not None
    assert len(multi.steps) == 2
    assert multi.steps[0].tool_name == "launch_app"
    assert multi.steps[0].arguments == {"app_name": "chrome"}
    assert multi.steps[1].tool_name == "set_volume"
    assert multi.steps[1].arguments == {"percent": 40}
    assert multi.steps[1].depends_on == []


def test_downloads_and_latest_pdf_plan_infers_dependency_and_folder():
    reg = _make_mock_registry()
    planner = TaskPlanner()

    plan = planner.build_plan("Open my Downloads folder and find the latest PDF.", reg)
    assert plan is not None
    assert len(plan.steps) == 2
    assert plan.steps[0].tool_name == "open_folder"
    assert plan.steps[0].arguments == {"folder": "downloads"}
    assert plan.steps[1].tool_name == "search_files"
    assert plan.steps[1].arguments == {
        "folder": "downloads",
        "extension": ".pdf",
        "sort_by": "modified_desc",
        "limit": 1,
    }
    assert plan.steps[1].depends_on == [1]


def test_vscode_project_and_run_tests_plan_marks_shell_step_unsupported():
    reg = _make_mock_registry()
    planner = TaskPlanner()

    plan = planner.build_plan("Open VS Code, open my ADAM project, and run its tests.", reg)
    assert plan is not None
    assert len(plan.steps) == 3
    assert plan.steps[0].tool_name == "launch_app"
    assert plan.steps[0].arguments == {"app_name": "vs code"}
    assert plan.steps[1].tool_name == "open_folder"
    assert plan.steps[1].arguments == {"folder": "adam"}
    assert plan.steps[2].tool_name is None
    assert "shell" in (plan.steps[2].unsupported_reason or "").lower()


def test_python_files_and_summarize_respects_safe_extension_allowlist():
    reg = _make_mock_registry()
    planner = TaskPlanner()

    plan = planner.build_plan("Find Python files in my project and summarize their purpose.", reg)
    assert plan is not None
    assert len(plan.steps) == 2
    assert plan.steps[0].tool_name is None
    assert ".py" in (plan.steps[0].unsupported_reason or "")
    assert plan.steps[1].needs_synthesis is True
    assert plan.steps[1].depends_on == [1]


def test_missing_information_asks_clarification_without_executable_steps():
    reg = _make_mock_registry()
    planner = TaskPlanner()

    plan_vol = planner.build_plan("Open Chrome and set volume", reg)
    assert plan_vol is not None
    assert plan_vol.missing_info_question is not None
    assert "volume" in plan_vol.missing_info_question.lower()

    plan_open = planner.build_plan("Open", reg)
    assert plan_open is not None
    assert plan_open.missing_info_question is not None


def test_duplicate_steps_removed_from_plan():
    reg = _make_mock_registry()
    planner = TaskPlanner()

    plan = planner.build_plan("Open Notepad and open Notepad and set volume to 30%", reg)
    assert plan is not None
    assert len(plan.steps) == 2
    assert [s.tool_name for s in plan.steps] == ["launch_app", "set_volume"]


# -----------------------------------------------------------------------------
# 2. Execution: dependencies, recovery, side-effect no-retry, cancellation
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_failed_prerequisite_skips_dependent_step():
    calls = []

    async def _exec(name, args, confirmed=False, cancel_token=None):
        calls.append(name)
        if name == "open_folder":
            return ToolResult.fail(name, "Downloads didn't open, sir.", "window not verified")
        return ToolResult.ok(name, "Found file.pdf, sir.")

    reg = _make_mock_registry(_exec)
    planner = TaskPlanner()
    plan = planner.build_plan("Open my Downloads folder and find the latest PDF", reg)
    outcome = await planner.execute_plan(plan, reg)

    assert calls == ["open_folder"]  # Step 2 MUST NOT execute when Step 1 failed
    assert outcome.failed_steps == [1]
    assert outcome.skipped_steps == [2]
    assert "skipped 1 dependent step" in outcome.spoken_report.lower()


@pytest.mark.asyncio
async def test_readonly_step_retries_once_but_side_effect_never_retries():
    attempts = {"search_files": 0, "launch_app": 0}

    async def _exec(name, args, confirmed=False, cancel_token=None):
        attempts[name] = attempts.get(name, 0) + 1
        if name == "search_files" and attempts[name] == 1:
            return ToolResult.timeout(name, 6.0)
        if name == "launch_app":
            return ToolResult.fail(name, "Launch timed out, sir.", "timeout")
        return ToolResult.ok(name, "Found report.pdf, sir.")

    reg = _make_mock_registry(_exec)
    planner = TaskPlanner(max_readonly_retries=1)
    plan = planner.build_plan("Open Chrome and find the latest PDF in Downloads", reg)
    outcome = await planner.execute_plan(plan, reg)

    assert attempts["search_files"] == 2  # Read-only transient timeout recovered safely
    assert attempts["launch_app"] == 1    # Side-effecting launch NEVER blindly retried
    assert outcome.completed_steps == [2]
    assert outcome.failed_steps == [1]


@pytest.mark.asyncio
async def test_cancellation_stops_remaining_steps_honestly():
    token = _FakeCancelToken()
    calls = []

    async def _exec(name, args, confirmed=False, cancel_token=None):
        calls.append(name)
        if name == "launch_app":
            token.cancel()
            return ToolResult.ok(name, "I've opened Chrome, sir.")
        return ToolResult.ok(name, "Volume set, sir.")

    reg = _make_mock_registry(_exec)
    planner = TaskPlanner()
    plan = planner.build_plan("Open Chrome and set volume to 50%", reg)
    outcome = await planner.execute_plan(plan, reg, cancel_token=token)

    assert calls == ["launch_app"]
    assert outcome.completed_steps == [1]
    assert outcome.cancelled_steps == [2]
    assert "cancel" in outcome.spoken_report.lower()


# -----------------------------------------------------------------------------
# 3. Confirmation-gated pause, resume, duplicate prevention, and cancel
# -----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_confirmation_gated_step_pauses_then_resumes_without_repeating_completed():
    calls = []

    async def _exec(name, args, confirmed=False, cancel_token=None):
        calls.append((name, confirmed))
        return ToolResult.ok(name, f"Done {name}, sir.")

    reg = _make_mock_registry(_exec)
    planner = TaskPlanner()
    plan = planner.build_plan("Set volume to 25% and then close Notepad", reg)
    assert plan is not None
    assert plan.steps[1].requires_confirmation is True

    # Run 1: step 1 succeeds, step 2 pauses awaiting confirmation
    out1 = await planner.execute_plan(plan, reg)
    assert out1.completed_steps == [1]
    assert out1.awaiting_confirmation_step == 2
    assert calls == [("set_volume", False)]
    assert "confirmation" in out1.spoken_report.lower()

    # Resume WITHOUT explicit confirmation -> stays paused, executes nothing
    out_hold = await planner.resume_active_plan(reg, confirm_paused_step=False)
    assert out_hold is not None
    assert out_hold.awaiting_confirmation_step == 2
    assert len(calls) == 1

    # Resume WITH explicit confirmation -> skips step 1, executes step 2 with confirmed=True
    out2 = await planner.resume_active_plan(reg, confirm_paused_step=True)
    assert out2 is not None
    assert out2.completed_steps == [1, 2]
    assert out2.awaiting_confirmation_step is None
    assert calls == [("set_volume", False), ("window_control", True)]
    assert planner.get_active_plan() is None


@pytest.mark.asyncio
async def test_cancel_active_plan_clears_paused_steps():
    reg = _make_mock_registry()
    planner = TaskPlanner()
    plan = planner.build_plan("Set volume to 20% and then lock my workstation", reg)
    out = await planner.execute_plan(plan, reg)
    assert out.awaiting_confirmation_step == 2

    ok, msg = planner.cancel_active_plan()
    assert ok is True
    assert "cancelled" in msg.lower()
    assert planner.get_active_plan() is None


# -----------------------------------------------------------------------------
# 4. Daemon integration + Gemini/Ollama fallback compatibility
# -----------------------------------------------------------------------------

def test_daemon_executes_multi_step_plan_and_supports_confirm_and_cancel():
    calls = []

    async def _exec(name, args, confirmed=False, cancel_token=None):
        calls.append((name, confirmed))
        return ToolResult.ok(name, f"Finished {name}, sir.")

    reg = _make_mock_registry(_exec)
    daemon = _make_fake_daemon(reg)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        r1 = daemon._execute_command_text("Set volume to 35% and then close Notepad", is_typed=True)
        assert "confirmation" in r1.lower()
        assert calls == [("set_volume", False)]

        r2 = daemon._execute_command_text("yes, confirm", is_typed=True)
        assert calls == [("set_volume", False), ("window_control", True)]
        assert "finished" in r2.lower()


def test_daemon_falls_back_to_model_router_for_unstructured_multi_step():
    reg = _make_mock_registry()
    daemon = _make_fake_daemon(reg)

    with patch("adam_daemon.UnifiedVoiceManager.speak"):
        reply = daemon._execute_command_text("Explain quantum entanglement and then give me a haiku", is_typed=True)

    assert reply == "Handled via model router, sir."
    daemon.model_router.run_with_tools.assert_called_once()
