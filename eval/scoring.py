"""Decides whether an answer is right. Plain code, so the same answer always scores the same."""

import re
from dataclasses import dataclass, field
from typing import Any

from eval.snapshot import Case

NUMBER = re.compile(
    r"(?<![\w.,])(?P<sign>[-\u2212]?)[$€£]?(?P<digits>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<decimals>\d+))?"
    r"(?:\s?(?P<scale>k|m|bn|thousand|million|billion)\b)?",
    re.IGNORECASE,
)
SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
# Rounding is fine, but not so far that the figure says something else.
MAX_ROUNDING = 0.005
UNKNOWN_NAME = re.compile(r"(column|relation|table) .*does not exist", re.IGNORECASE)


@dataclass
class ToolCall:
    name: str
    ok: bool
    error: str | None = None
    output: str = field(default="", repr=False)


@dataclass
class Outcome:
    """What the agent did with one case."""

    case_id: str
    answer: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    seconds: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None  # The run itself broke off, for example at a rate limit.


@dataclass
class Score:
    case_id: str
    answer_ok: bool
    tools_ok: bool
    data_ok: bool | None  # Whether the tools returned the expected values. None: nothing to check.
    sql_queries: int
    unknown_names: int  # Queries on columns or tables that do not exist.
    problems: list[str]

    @property
    def passed(self) -> bool:
        return self.answer_ok and self.tools_ok


def normalize(text: str) -> str:
    return re.sub(r"[*`]", "", text).replace("_", " ").casefold()


def states_number(text: str, expected: float | int) -> bool:
    """Whether a number in the text is the expected one, at the precision it is written with."""
    for match in NUMBER.finditer(text):
        decimals = match["decimals"] or ""
        scale = SCALES.get((match["scale"] or "").lower(), 1)
        value = float(match["digits"].replace(",", "") + "." + (decimals or "0")) * scale
        value = -value if match["sign"] else value
        gap = abs(value - expected)
        if isinstance(expected, int):
            if gap == 0:
                return True
        # The expected values are rounded to 2 decimals or more. Tools may return more than that.
        elif gap <= max(0.5 * scale / 10 ** len(decimals), 0.005) + 1e-9 and (
            gap <= MAX_ROUNDING * abs(expected)
        ):
            return True
    return False


def states(text: str, value: Any) -> bool:
    if isinstance(value, int | float):
        return states_number(text, value)
    return normalize(str(value)) in normalize(text)


def states_row(lines: list[str], row: list[Any]) -> bool:
    """Whether each figure stands on a line with its name.

    They need not share one line: a comparison may have a line per period.
    """
    names = [value for value in row if isinstance(value, str)]
    named = [line for line in lines if all(states(line, name) for name in names)]
    figures = [value for value in row if not isinstance(value, str)]
    return bool(named) and all(any(states(line, v) for line in named) for v in figures)


def missing_values(text: str, expected: list[list[Any]], match: str) -> list[Any]:
    """The expected values, or whole rows, that the text does not state."""
    if match == "rows":
        lines = text.splitlines()
        return [row for row in expected if not states_row(lines, row)]
    return [value for row in expected for value in row if not states(text, value)]


def in_order(wanted: list[str], names: list[str]) -> bool:
    rest = iter(names)
    return all(name in rest for name in wanted)


def score(case: Case, outcome: Outcome) -> Score:
    answer_problems, tool_problems = [], []
    if case.expected is not None:
        missing = missing_values(outcome.answer, case.expected, case.match)
        if missing:
            answer_problems.append(f"the answer lacks {missing[:3]}")
    if case.says and not re.search(case.says, outcome.answer):
        answer_problems.append("the answer does not say what it should")
    if case.not_says and re.search(case.not_says, outcome.answer):
        answer_problems.append("the answer says what it must not")

    succeeded = [call.name for call in outcome.calls if call.ok]
    if not in_order(case.tools, succeeded):
        tool_problems.append(f"expected {case.tools}, got {succeeded}")
    if used := set(case.no_tools) & set(succeeded):
        tool_problems.append(f"must not use {sorted(used)}")
    if len(outcome.calls) > case.max_tool_calls:
        tool_problems.append(f"{len(outcome.calls)} tool calls, at most {case.max_tool_calls}")

    queries = [call for call in outcome.calls if call.name == "sql_query_runner"]
    data_ok = None
    if case.expected is not None:
        output = "\n".join(call.output for call in outcome.calls if call.ok)
        data_ok = not missing_values(output, case.expected, "any")
    return Score(
        case_id=case.id,
        answer_ok=not answer_problems,
        tools_ok=not tool_problems,
        data_ok=data_ok,
        sql_queries=len(queries),
        unknown_names=sum(bool(UNKNOWN_NAME.search(call.error or "")) for call in queries),
        problems=answer_problems + tool_problems,
    )
