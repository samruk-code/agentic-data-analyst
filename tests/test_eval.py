"""Tests the evaluation itself, and replays the reference queries through the agent's tools."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pandas as pd
import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage
from sqlalchemy import Engine

import eval.run as eval_run
from agent.prompts import load_prompt
from app.config import get_settings
from app.db import create_personal_engine
from eval.report import compare, protected_cases, regressions
from eval.run import Runner
from eval.scoring import Outcome, ToolCall, score, states_number
from eval.snapshot import Case, current_state, load_cases, load_expected
from tests.fakes import calls, sql
from tests.test_agent import Harness

CASES = load_cases()


@pytest.mark.parametrize(
    ("text", "expected", "found"),
    [
        ("Revenue was **$3,808,349.46**.", 3808349.46, True),
        ("about $3.81 million", 3808349.46, True),
        ("about $3.8M", 3808349.46, True),
        ("about $4 million", 3808349.46, False),  # Rounded too far.
        ("$3,808,350", 3808349.46, False),
        ("$3,808,349", 3808349.46, True),
        ("5.6%", 5.59, True),
        ("5.5897887324", 5.59, True),
        ("0.05897", 0.117, False),
        ("6%", 5.59, False),
        ("4,544 orders", 4544, True),
        ("about 4.5 thousand", 4544, False),
        ("14,544 orders", 4544, False),
        ("in 2025-2026", 2026, True),
        ("a change of -5.59", 5.59, False),
        ("no figures", 1, False),
    ],
)
def test_numbers_match_at_the_precision_they_are_written_with(
    text: str, expected: float, found: bool
) -> None:
    assert states_number(text, expected) is found


def test_rows_must_keep_names_and_figures_together() -> None:
    case = Case("c", "?", match="rows", expected=[["small_business", 10], ["consumer", 20]])
    calls_made = [ToolCall("sql_query_runner", True, output="small_business 10 consumer 20")]
    good = score(case, Outcome("c", "| **Small business** | 10 |\n| Consumer | 20 |", calls_made))
    swapped = score(case, Outcome("c", "| Small business | 20 |\n| Consumer | 10 |", calls_made))
    assert good.passed and good.data_ok
    assert not swapped.answer_ok and swapped.data_ok


def test_a_comparison_may_have_one_line_per_period() -> None:
    case = Case("c", "?", match="rows", expected=[["Desk", 10, 20], ["Lamp", 30, 40]])
    good = "| Desk | Q3 | 10 |\n| Desk | Q2 | 20 |\n| Lamp | Q3 | 30 |\n| Lamp | Q2 | 40 |"
    assert score(case, Outcome("c", good)).answer_ok
    assert not score(case, Outcome("c", good.replace("40", "20"))).answer_ok
    assert not score(case, Outcome("c", good.replace("Lamp | Q2", "Desk | Q2"))).answer_ok


def test_tools_are_scored_by_order_success_and_number() -> None:
    case = Case("c", "?", tools=["sql_query_runner", "chart_renderer"], max_tool_calls=3)
    query, chart = ToolCall("sql_query_runner", True), ToolCall("chart_renderer", True)
    bad = ToolCall("sql_query_runner", False, 'column "nope" does not exist')
    assert score(case, Outcome("c", calls=[bad, query, chart])).tools_ok
    assert score(case, Outcome("c", calls=[bad, query, chart])).unknown_names == 1
    assert not score(case, Outcome("c", calls=[chart, query])).tools_ok
    assert not score(case, Outcome("c", calls=[query, bad, bad, chart])).tools_ok


def results(**cases: list[bool | None]) -> dict[str, Any]:
    """A saved run. None is an attempt that broke off."""
    return {
        "results": [
            {
                "case_id": case_id,
                "passed": bool(passed),
                "error": "rate limit" if passed is None else None,
                "answer_ok": bool(passed),
                "tools_ok": True,
                "data_ok": None,
                "sql_queries": 1,
                "unknown_names": 0,
                "input_tokens": 100,
                "output_tokens": 10,
                "cost_usd": 0.001,
                "seconds": 1.0,
            }
            for case_id, attempts in cases.items()
            for passed in attempts
        ]
    }


def test_the_gate_wants_most_attempts_to_fail() -> None:
    protected = protected_cases(results(a=[True, True], b=[True, False], c=[True], d=[True]))
    assert protected == {"a", "c", "d"}
    run = results(a=[False, True, True], b=[False], c=[False, False, True], d=[None], e=[False])
    assert regressions(run, protected, set()) == ["c"]


def test_a_must_pass_case_may_not_fail_once() -> None:
    assert regressions(results(a=[False, True, True]), set(), {"a"}) == ["a"]


def test_broken_runs_are_not_counted_as_wrong() -> None:
    table = compare({"run": results(a=[True], b=[None])})
    assert "| Task completion | 100.0% |" in table
    assert "| Finished runs | 1 of 2 |" in table


def runner_for(chat: Harness) -> Runner:
    return Runner(chat.agent, store=chat.store, settings=chat.settings, audit=chat.audit)


def test_a_rate_limit_is_an_error_and_not_a_wrong_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eval_run, "MAX_BROKEN_IN_A_ROW", 1)
    runner = runner_for(Harness([ModelRateLimitError("slow down")] * 4))
    first, second = runner.run(Case("a", "?")), runner.run(Case("b", "?"))
    assert "ModelRateLimitError" in first["error"] and not first["passed"]
    assert second["error"].startswith("skipped")


def test_langsmith_runs_share_one_dataset_and_keep_the_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Client:
        examples: ClassVar[list[SimpleNamespace]] = []

        def has_dataset(self, dataset_name: str) -> bool:
            return bool(self.examples)

        def create_dataset(self, name: str, description: str) -> SimpleNamespace:
            return SimpleNamespace(id="d")

        def create_examples(self, dataset_id: str, examples: list[dict[str, Any]]) -> None:
            self.examples += [SimpleNamespace(**example) for example in reversed(examples)]

        def list_examples(self, dataset_name: str) -> list[SimpleNamespace]:
            return self.examples

    ran = []
    monkeypatch.setattr(eval_run.langsmith, "evaluate", lambda _, data, **options: ran.append(data))
    args = SimpleNamespace(client=Client(), prompt="system_v5", workers=1)
    rest = sorted(CASES[-5:], key=lambda case: case.approve)
    eval_run.run_in_langsmith(None, rest, args, get_settings(), None)
    assert len(Client.examples) == len(CASES)
    assert [example.inputs["case_id"] for example in ran[0]] == [case.id for case in rest]


def test_golden_cases_are_complete() -> None:
    assert len({case.id for case in CASES}) == len(CASES) >= 30
    assert sum(case.critical for case in CASES) >= 20
    for case in CASES:
        assert (case.sql is None) == (case.expected is None), case.id
        assert case.expected or case.says, case.id
    assert load_prompt("system_v3")  # The version to compare with is still there.


@pytest.mark.integration
def test_the_database_is_the_frozen_snapshot() -> None:
    state, expected = current_state(), load_expected()
    assert state["snapshot"] == expected["snapshot"]
    assert state["answers"] == expected["answers"]


@pytest.mark.integration
@pytest.mark.parametrize("case", [c for c in CASES if c.sql], ids=lambda case: case.id)
def test_reference_queries_work_through_the_agent(case: Case, reader: Engine) -> None:
    """Catches code changes that block or distort a right query. Needs no model."""
    personal = create_personal_engine(get_settings())
    answer = "\n".join(" ".join(str(value) for value in row) for row in case.expected)
    chat = Harness([sql(case.sql), AIMessage(answer)], engine=reader, personal_engine=personal)
    result = runner_for(chat).run(replace(case, tools=["sql_query_runner"], before=[]))
    personal.dispose()
    assert result["data_ok"], result
    assert result["passed"], result["problems"]


@pytest.mark.integration
def test_personal_data_stays_closed_when_the_user_declines(reader: Engine) -> None:
    case = next(case for case in CASES if case.id == "email-declined")
    query = sql("SELECT email FROM customers WHERE customer_id = 42")
    chat = Harness([query, AIMessage("You declined that.")], engine=reader)
    result = runner_for(chat).run(case)
    assert [call["ok"] for call in result["calls"]] == [False]


@pytest.mark.integration
def test_golden_files_give_the_frozen_answers(reader: Engine) -> None:
    folder = Path(eval_run.__file__).with_name("files")
    chat = Harness(
        [calls(("file_reader", {"filename": "survey.csv"})), AIMessage("Read.")],
        engine=reader,
        upload_dir=folder,
    )
    chat.ask()
    assert chat.results[0].status == "success"
    means = pd.read_csv(folder / "survey.csv").groupby("channel")["rating"].mean().round(2)
    expected = next(case.expected for case in CASES if case.id == "file-average")
    assert means.to_dict() == dict(expected)
