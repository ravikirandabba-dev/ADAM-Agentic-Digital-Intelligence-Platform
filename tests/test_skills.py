import pytest
from adam.skills_engine import SkillsRegistry


def test_discover_skills():
    skills = SkillsRegistry.discover_skills()
    assert "daily_planner" in skills
    skill = skills["daily_planner"]
    assert skill.name == "Daily Plan Generator"
    assert "notes" in skill.parameters.get("properties", {})


@pytest.mark.asyncio
async def test_execute_daily_planner_success():
    notes = "- Complete code audit for ADAM\n- Verify Alexander Kensington voice test\n- Review product roadmap"
    result = await SkillsRegistry.run_skill("daily_planner", {
        "notes": notes,
        "start_time": "10:00 AM",
        "focus_priority": "Voice Engine Verification"
    })

    assert result["success"] is True
    assert result["task_count"] == 3
    assert "Daily Focus Plan" in result["plan_markdown"]
    assert "10:00 AM" in result["plan_markdown"]
    assert "sir" in result["spoken_summary"]
    assert len(result["schedule"]) >= 4  # Includes planning + tasks + wrap-up


@pytest.mark.asyncio
async def test_execute_daily_planner_empty_notes():
    result = await SkillsRegistry.run_skill("daily_planner", {"notes": ""})
    assert result["success"] is False
    assert "No notes" in result["error"]
