import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from langchain_core.exceptions import ModelAuthenticationError, ModelRateLimitError
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine

import tools.registry
from agent.audit import MemoryAuditLog
from agent.checkpoints import create_serializer
from agent.core import build_agent
from agent.llm import create_model
from agent.review import Review
from agent.session import Answer, ChatSession, FigureReady, ToolRequested
from app.config import Settings, get_settings
from app.db import create_readonly_engine
from tests.fakes import (
    FakeRetriever,
    Reply,
    ScriptedModel,
    SmallModel,
    UnsafeLocalSandbox,
    calls,
    sql,
)
from tools.envelope import ErrorType, ToolError, ToolResult
from tools.store import ResultStore

DONE = AIMessage("Done.")


class Harness:
    def __init__(
        self,
        script: list[Reply],
        approve: Callable[[Review], bool] = lambda review: review.kind != "more_steps",
        small: list[Reply] | None = None,
        real: bool = False,
        **options: object,
    ):
        build = {
            key: options.pop(key)
            for key in ("confirm_python", "personal_engine", "engine", "sandbox")
            if key in options
        }
        self.audit = options.pop("audit", None) or MemoryAuditLog()
        settings = Settings(_env_file=None, **options)
        build.setdefault("sandbox", UnsafeLocalSandbox())
        build.setdefault("engine", create_engine(settings.readonly_database_url))
        self._folder = TemporaryDirectory()  # Deleted together with the harness.
        self.store = ResultStore(Path(self._folder.name))
        self.small = SmallModel(script=small or [])
        self.model = ScriptedModel(script=script)
        if real:
            self.model = self.small = create_model(get_settings())
        self.settings = settings
        self.agent = build_agent(
            self.model,
            small_model=self.small,
            checkpointer=InMemorySaver(serde=create_serializer()),
            store=self.store,
            settings=settings,
            retriever=FakeRetriever(),
            as_of=date(2026, 12, 25),
            retry_delay_s=0,
            audit=self.audit,
            **build,
        )
        self.session = ChatSession(
            self.agent,
            store=self.store,
            model_name="scripted",
            approve=approve,
            audit=self.audit,
            settings=settings,
        )

    def ask(self, question: str = "question") -> str:
        self.events = list(self.session.ask(question))
        assert isinstance(self.events[-1], Answer)
        self.assert_history_is_valid()
        return self.events[-1].text

    @property
    def history(self) -> list[BaseMessage]:
        return self.session.history

    @property
    def results(self) -> list[ToolMessage]:
        return [message for message in self.history if isinstance(message, ToolMessage)]

    def assert_history_is_valid(self) -> None:
        """Every tool call has exactly one result, and no reply is empty."""
        requested = [
            call["id"]
            for message in self.history
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        ]
        assert sorted(requested) == sorted(message.tool_call_id for message in self.results)
        for message in self.history:
            if isinstance(message, AIMessage):
                assert message.text or message.tool_calls


@pytest.fixture
def queries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the database. Queries with BAD fail, STALE is stale, CRASH raises."""
    ran: list[str] = []

    def fake(query: str, **kwargs: object) -> ToolResult:
        ran.append(query)
        if "CRASH" in query:
            raise RuntimeError("secret detail")
        for word, error in (("BAD", ErrorType.SQL_ERROR), ("STALE", ErrorType.STALE_REFERENCE)):
            if word in query:
                return ToolResult.fail({}, ToolError(error, "It failed."))
        return ToolResult.ok({}, {"rows": [{"n": 1}]})

    monkeypatch.setattr(tools.registry, "run_sql_query", fake)
    return ran


def test_answers_with_a_tool_and_keeps_the_conversation(queries: list[str]) -> None:
    chat = Harness([sql("SELECT 1"), AIMessage("One."), AIMessage("Still one.")])
    assert chat.ask("first") == "One."
    assert chat.events[0] == ToolRequested("sql_query_runner")
    assert chat.ask("second") == "Still one."
    assert [m.text for m in chat.model.seen[-1] if m.type == "human"] == ["first", "second"]


def test_tool_errors_reach_the_model_so_it_can_correct_itself(queries: list[str]) -> None:
    def correct(messages: list[BaseMessage]) -> AIMessage:
        assert json.loads(messages[-1].text)["error_type"] == "sql_error"
        return sql("SELECT good")

    assert Harness([sql("SELECT BAD"), correct, DONE]).ask() == "Done."
    assert queries == ["SELECT BAD", "SELECT good"]


def test_bad_arguments_and_unknown_tools_never_run(queries: list[str]) -> None:
    chat = Harness(
        [calls(("sql_query_runner", {"query": "SELECT 1", "row_limit": 0}), ("nope", {})), DONE]
    )
    assert chat.ask() == "Done."
    assert queries == []
    assert all(message.status == "error" for message in chat.results)


def test_stops_at_the_tool_call_limit(queries: list[str]) -> None:
    chat = Harness([sql(f"SELECT {n}") for n in range(20)])
    assert "limit of 10 tool calls" in chat.ask()
    assert len(queries) == 10


def test_parallel_calls_count_separately(queries: list[str]) -> None:
    batch = [("sql_query_runner", {"query": f"SELECT {n}"}) for n in range(8)]
    more = [("sql_query_runner", {"query": f"SELECT {n}"}) for n in range(8, 11)]
    assert "limit of 10" in Harness([calls(*batch), calls(*more)]).ask()
    assert len(queries) == 8


def test_limits_reset_with_each_question(queries: list[str]) -> None:
    turns = [[*(sql(f"SELECT {n}") for n in range(6)), DONE] for _ in range(2)]
    chat = Harness([*turns[0], *turns[1]])
    assert chat.ask() == chat.ask() == "Done."
    assert len(queries) == 12


def test_a_repeated_call_is_blocked_then_ends_the_turn(queries: list[str]) -> None:
    chat = Harness([sql("SELECT 1"), sql("SELECT 1"), sql("SELECT 1")])
    assert "repeating the same step" in chat.ask()
    assert queries == ["SELECT 1"]


def test_the_model_can_recover_from_one_repeat(queries: list[str]) -> None:
    assert Harness([sql("SELECT 1"), sql("SELECT 1"), sql("SELECT 2"), DONE]).ask() == "Done."
    assert queries == ["SELECT 1", "SELECT 2"]


def test_a_call_may_be_repeated_after_a_stale_reference(queries: list[str]) -> None:
    assert Harness([sql("SELECT 1"), sql("STALE"), sql("SELECT 1"), DONE]).ask() == "Done."
    assert queries == ["SELECT 1", "STALE", "SELECT 1"]


def test_stops_after_three_failed_retries(queries: list[str]) -> None:
    chat = Harness([sql(f"BAD {n}") for n in range(9)])
    assert "kept failing after 3 retries" in chat.ask()
    assert len(queries) == 4


def test_a_success_resets_the_failure_count(queries: list[str]) -> None:
    script = [sql(f"BAD {n}") for n in range(3)] + [sql("SELECT 1")]
    script += [sql(f"BAD again {n}") for n in range(3)]
    assert Harness([*script, DONE]).ask() == "Done."


def test_a_crash_is_reported_without_its_details(
    queries: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    chat = Harness([sql("CRASH"), DONE])
    assert chat.ask() == "Done."
    assert "RuntimeError" in chat.results[0].text
    assert "secret detail" not in chat.results[0].text
    assert "secret detail" in caplog.text


@pytest.mark.parametrize(
    "broken",
    [
        AIMessage(""),
        AIMessage(
            "",
            invalid_tool_calls=[
                {"name": "sql_query_runner", "args": "{", "id": "x", "error": "bad JSON"}
            ],
        ),
    ],
)
def test_an_unusable_reply_is_prompted_again_once(broken: AIMessage) -> None:
    assert Harness([broken.model_copy(), DONE]).ask() == "Done."
    chat = Harness([broken.model_copy(), broken.model_copy(), DONE])
    assert "did not return a usable answer" in chat.ask()
    assert chat.ask() == "Done."


def test_rate_limits_are_retried_but_a_bad_key_is_not() -> None:
    assert Harness([ModelRateLimitError("slow down"), DONE]).ask() == "Done."
    chat = Harness([ModelAuthenticationError("bad key"), DONE])
    with pytest.raises(ModelAuthenticationError):
        chat.ask()
    assert len(chat.model.seen) == 1


@pytest.mark.parametrize("failure", [ValueError("boom"), KeyboardInterrupt()])
def test_a_broken_turn_leaves_no_trace(queries: list[str], failure: BaseException) -> None:
    chat = Harness([AIMessage("Hello."), sql("SELECT 1"), failure, AIMessage("Fine.")])
    chat.ask("first")
    with pytest.raises(type(failure)):
        chat.ask("broken")
    assert chat.ask("third") == "Fine."
    assert [m.text for m in chat.history if m.type == "human"] == ["first", "third"]


def test_python_runs_only_when_approved() -> None:
    python = calls(("python_executor", {"code": "result = 6 * 7"}))
    shown: list[str] = []
    chat = Harness(
        [python.model_copy(deep=True), DONE],
        approve=lambda r: not shown.append(r.content),
        confirm_python=True,
    )
    chat.ask()
    assert shown == ["result = 6 * 7"]
    assert json.loads(chat.results[0].text)["data"]["result"] == 42

    chat = Harness([python, DONE], approve=lambda review: False, confirm_python=True)
    chat.ask()
    assert "chose not to run" in chat.results[0].text


def test_each_parallel_python_call_gets_its_own_decision(queries: list[str]) -> None:
    batch = calls(
        ("python_executor", {"code": "result = 'yes'"}),
        ("sql_query_runner", {"query": "SELECT 1"}),
        ("python_executor", {"code": "result = 'no'"}),
    )
    chat = Harness([batch, DONE], approve=lambda r: "yes" in r.content, confirm_python=True)
    chat.ask()
    assert [message.status for message in chat.results] == ["success", "success", "error"]
    assert queries == ["SELECT 1"]


def test_an_approval_does_not_reset_the_tool_call_limit(queries: list[str]) -> None:
    script = [sql(f"SELECT {n}") for n in range(9)]
    script += [calls(("python_executor", {"code": "result = 1"})), sql("SELECT 99")]
    assert "limit of 10" in Harness(script, confirm_python=True).ask()
    assert len(queries) == 9


def test_trace_counts_steps_and_failures(queries: list[str]) -> None:
    usage = {"input_tokens": 1200, "output_tokens": 5, "total_tokens": 1205}
    chat = Harness([sql("BAD"), AIMessage("Done.", usage_metadata=usage)])
    chat.ask()
    assert [(step.kind, step.ok) for step in chat.session.trace.steps] == [
        ("model", True),  # The small model reads the question first.
        ("model", True),
        ("tool", False),
        ("model", True),
    ]
    assert "(intent)" in chat.session.trace.details()
    assert "3 model calls, 1 tool calls, 1,200 tokens in, 5 out" in chat.session.trace.details()


@pytest.mark.integration
def test_question_to_chart_with_a_corrected_query(store: ResultStore) -> None:
    """The whole loop on the real database. The figures are checked against the seed data."""
    query = """
        WITH sales AS (
            SELECT p.name AS product, date_trunc('quarter', o.ordered_at)::date::text AS quarter,
                   sum(i.quantity * i.unit_price * (1 - i.discount))::numeric(12, 2) AS revenue
            FROM order_items i JOIN orders o USING (order_id) JOIN products p USING (product_id)
            WHERE o.status = 'completed'
              AND o.ordered_at >= '2026-04-01' AND o.ordered_at < '2026-10-01'
            GROUP BY 1, 2
        ), best AS (
            SELECT product, revenue AS q3 FROM sales WHERE quarter = '2026-07-01'
            ORDER BY revenue DESC LIMIT 10
        )
        SELECT product, quarter, revenue FROM sales JOIN best USING (product)
        ORDER BY q3 DESC, quarter DESC
    """

    def draw(messages: list[BaseMessage]) -> AIMessage:
        data = json.loads(messages[-1].text)["data"]
        assert len(data["rows"]) == 20
        spec = {"x": "product", "y": "revenue", "group_by": "quarter", "title": "Top products"}
        return calls(
            ("chart_renderer", {"result_id": data["result_id"], "chart_type": "bar", **spec})
        )

    def answer(messages: list[BaseMessage]) -> AIMessage:
        rows = json.loads(messages[-3].text)["data"]["rows"]
        return AIMessage(json.dumps(rows[:2]))

    settings = get_settings()
    engine = create_readonly_engine(settings)
    script = [sql(query.replace("i.discount", "i.rebate")), sql(query), draw, answer]
    agent = build_agent(
        ScriptedModel(script=script),
        small_model=SmallModel(),
        checkpointer=InMemorySaver(serde=create_serializer()),
        store=store,
        engine=engine,
        settings=settings,
        retriever=FakeRetriever(),
        as_of=date(2026, 12, 25),
        audit=(audit := MemoryAuditLog()),
    )
    session = ChatSession(
        agent,
        store=store,
        model_name="scripted",
        approve=lambda review: False,
        audit=audit,
        settings=settings,
    )
    try:
        events = list(session.ask("Top 10 products by revenue last quarter vs the prior one"))
    finally:
        engine.dispose()
    figures = [event for event in events if isinstance(event, FigureReady)]
    assert len(figures) == 1
    assert figures[0].png.startswith(b"\x89PNG")
    assert json.loads(events[-1].text) == [
        {"product": "Premium Bookshelf", "quarter": "2026-07-01", "revenue": 160372.72},
        {"product": "Premium Bookshelf", "quarter": "2026-04-01", "revenue": 131630.27},
    ]
