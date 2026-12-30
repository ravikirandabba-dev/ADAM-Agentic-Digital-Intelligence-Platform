"""
Daily Plan Generator Skill Handler.
Turns unorganized notes into a clean, actionable time-blocked schedule.
"""

from datetime import datetime, timedelta
import re


async def execute(params: dict, context: dict = None) -> dict:
    notes = params.get("notes", "").strip()
    start_time_str = params.get("start_time", "09:00 AM").strip()
    focus_priority = params.get("focus_priority", "").strip()

    if not notes:
        return {
            "success": False,
            "error": "No notes were provided to generate a plan.",
            "plan_markdown": "",
            "spoken_summary": "I didn't receive any notes to schedule, sir."
        }

    # Split notes into individual tasks / lines
    raw_lines = [
        re.sub(r"^[-*•\d\.\)]\s*", "", line).strip()
        for line in notes.splitlines()
        if line.strip()
    ]

    # Filter out empty lines
    tasks = [line for line in raw_lines if line]
    if not tasks:
        tasks = [notes]

    # Parse initial start time
    start_hour = 9
    start_minute = 0
    time_match = re.search(r"(\d{1,2}):?(\d{2})?\s*(am|pm)?", start_time_str, re.IGNORECASE)
    if time_match:
        h = int(time_match.group(1))
        m = int(time_match.group(2)) if time_match.group(2) else 0
        meridiem = time_match.group(3).lower() if time_match.group(3) else None
        if meridiem == "pm" and h < 12:
            h += 12
        elif meridiem == "am" and h == 12:
            h = 0
        start_hour, start_minute = h, m

    current_dt = datetime.now().replace(hour=start_hour, minute=start_minute, second=0, microsecond=0)

    schedule = []
    # Morning check-in block
    schedule.append({
        "time": current_dt.strftime("%I:%M %p"),
        "task": f"Morning Setup & Priority Alignment: {focus_priority or 'Review Day Plan'}",
        "duration_mins": 30,
        "type": "planning"
    })
    current_dt += timedelta(minutes=30)

    # Allocate 45-60 min blocks for tasks
    for i, task in enumerate(tasks):
        duration = 45 if len(tasks) > 4 else 60
        # Add a short break after every 2 tasks
        if i > 0 and i % 2 == 0:
            schedule.append({
                "time": current_dt.strftime("%I:%M %p"),
                "task": "Strategic Rest & Coffee Break",
                "duration_mins": 15,
                "type": "break"
            })
            current_dt += timedelta(minutes=15)

        schedule.append({
            "time": current_dt.strftime("%I:%M %p"),
            "task": task,
            "duration_mins": duration,
            "type": "focus"
        })
        current_dt += timedelta(minutes=duration)

    # Wrap up block
    schedule.append({
        "time": current_dt.strftime("%I:%M %p"),
        "task": "Daily Wrap-up, Wins & Tomorrow Prep",
        "duration_mins": 30,
        "type": "review"
    })

    # Build Markdown plan
    md_lines = [
        f"### 🗓️ Daily Focus Plan (Asia/Kolkata)",
        f"**Primary Focus:** {focus_priority or 'Core Deliverables'}",
        f"**Total Tasks Planned:** {len(tasks)}",
        "",
        "| Time | Duration | Activity | Category |",
        "| :--- | :--- | :--- | :--- |"
    ]
    for item in schedule:
        cat_icon = "🎯 Focus" if item["type"] == "focus" else ("☕ Break" if item["type"] == "break" else "📋 Admin")
        md_lines.append(f"| {item['time']} | {item['duration_mins']}m | {item['task']} | {cat_icon} |")

    # Build spoken summary for Alexander's voice output
    top_tasks = ", ".join(tasks[:2])
    spoken = (
        f"I've organized your day starting at {start_time_str}, sir. "
        f"We have {len(tasks)} main focus blocks queued up, starting with {top_tasks}. "
        f"Your complete schedule is ready on screen."
    )

    return {
        "success": True,
        "task_count": len(tasks),
        "schedule": schedule,
        "plan_markdown": "\n".join(md_lines),
        "spoken_summary": spoken
    }
