# Daily Plan Generator (`daily_planner`)

Turns unorganized bullet points or raw notes into a time-blocked day plan.

## When to Use
Trigger this skill whenever Ravi shares a list of things to do, unorganized notes, or asks to plan his day.

## Input Parameters
- `notes` (string, required): Raw text containing notes, bullet points, or list of tasks.
- `start_time` (string, optional): Time to begin the schedule (default: "09:00 AM").
- `focus_priority` (string, optional): Overarching theme or highest priority goal for the day.

## Output
Returns a structured JSON response containing:
- `schedule`: Array of time blocks with duration and category.
- `plan_markdown`: Visual schedule formatted as a GitHub-flavored markdown table.
- `spoken_summary`: Concise, natural phrasing suitable for Adam's ElevenLabs voice output.
