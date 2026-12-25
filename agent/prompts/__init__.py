"""Versioned system prompts. A change in behavior gets a new file, so that runs stay comparable."""

from datetime import date, timedelta
from pathlib import Path
from string import Template

PROMPT_VERSION = "system_v5"


def load_prompt(name: str) -> str:
    return Path(__file__).with_name(f"{name}.md").read_text(encoding="utf-8")


def _quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


def _quarter(start: date, end: date) -> str:
    return f"Q{(start.month + 2) // 3} {start.year} ({start} to {end})"


def render_system_prompt(as_of: date, version: str = PROMPT_VERSION) -> str:
    current = _quarter_start(as_of)
    last_end = current - timedelta(days=1)
    last = _quarter_start(last_end)
    prior_end = last - timedelta(days=1)
    return Template(load_prompt(version)).substitute(
        as_of=as_of.isoformat(),
        weekday=as_of.strftime("%A"),
        current_quarter=_quarter(current, as_of),
        last_quarter=_quarter(last, last_end),
        prior_quarter=_quarter(_quarter_start(prior_end), prior_end),
    )
