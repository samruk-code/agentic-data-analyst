"""Saved conversations, on the real database: uv run pytest -m integration"""

import json
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from psycopg import sql as pgsql
from sqlalchemy import Engine, text
from sqlalchemy.exc import ProgrammingError

from agent.audit import MemoryAuditLog
from agent.checkpoints import SessionStore, open_sessions
from agent.core import build_agent
from agent.session import Answer, ChatSession
from app import cli
from app.config import get_settings
from tests.fakes import (
    FakeRetriever,
    ScriptedModel,
    SmallModel,
    UnsafeLocalSandbox,
    calls,
    intent,
    sql,
)
from tools.store import ResultStore

pytestmark = pytest.mark.integration

SCHEMA = f"agent_state_test_{uuid4().hex[:8]}"
DONE = AIMessage("Done.")


@pytest.fixture(scope="module")
def sessions() -> Iterator[SessionStore]:
    with open_sessions(get_settings(), SCHEMA) as opened:
        yield opened
        with opened._pool.connection() as connection:
            connection.execute(pgsql.SQL("DROP SCHEMA {} CASCADE").format(pgsql.Identifier(SCHEMA)))


Open = Callable[..., ChatSession]


@pytest.fixture
def open_chat(sessions: SessionStore, reader: Engine, store: ResultStore) -> Open:
    audit = MemoryAuditLog()

    def open_chat(
        script: list, small: list | None = None, session_id: str | None = None, **options: object
    ) -> ChatSession:
        agent = build_agent(
            ScriptedModel(script=script),
            small_model=SmallModel(script=small or []),
            checkpointer=sessions.saver,
            store=store,
            engine=reader,
            settings=get_settings(),
            retriever=FakeRetriever(),
            as_of=date(2026, 12, 25),
            audit=audit,
            sandbox=UnsafeLocalSandbox(),
            confirm_python=True,
        )
        options.setdefault("approve", lambda review: True)
        return ChatSession(
            agent,
            store=store,
            model_name="scripted",
            session_id=session_id,
            audit=audit,
            settings=get_settings(),
            **options,
        )

    return open_chat


def ask(chat: ChatSession, question: str) -> str:
    return list(chat.ask(question))[-1].text


def rows(sessions: SessionStore, table: str, session_id: str) -> int:
    with sessions._pool.connection() as connection:
        query = pgsql.SQL("SELECT count(*) AS n FROM {} WHERE thread_id = %s")
        query = query.format(pgsql.Identifier(table))
        return connection.execute(query, (session_id,)).fetchone()["n"]


def test_a_conversation_goes_on_in_another_process(sessions: SessionStore, open_chat: Open) -> None:
    first = open_chat([sql("SELECT 41 + 1 AS n"), AIMessage("42.")])
    assert ask(first, "first") == "42."
    assert rows(sessions, "checkpoints", first.session_id) == 1
    assert sessions.latest() == first.session_id
    assert sessions.exists(first.session_id)
    assert not sessions.exists("nope")

    second = open_chat([AIMessage("Still 42.")], session_id=first.session_id)
    assert second.unfinished_question is None
    assert ask(second, "second") == "Still 42."
    human = [message.text for message in second.history if message.type == "human"]
    assert human == ["first", "second"]


@pytest.mark.parametrize("turns_before", [0, 1])
def test_a_broken_turn_is_dropped_from_the_same_thread(
    sessions: SessionStore, open_chat: Open, turns_before: int
) -> None:
    script = [DONE] * turns_before + [sql("SELECT 1"), ValueError("boom"), AIMessage("Fine.")]
    chat = open_chat(script)
    session_id = chat.session_id
    for _ in range(turns_before):
        ask(chat, "good")
    with pytest.raises(ValueError, match="boom"):
        ask(chat, "broken")
    assert ask(chat, "next") == "Fine."
    assert chat.session_id == session_id
    human = [message.text for message in chat.history if message.type == "human"]
    assert human == ["good"] * turns_before + ["next"]
    assert rows(sessions, "checkpoints", session_id) == 1


@pytest.mark.parametrize("moment", ["model", "approval"])
def test_a_killed_process_resumes_where_it_stopped(
    open_chat: Open, store: ResultStore, moment: str
) -> None:
    session_id = str(uuid4())
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.killed_turn", SCHEMA, session_id, store._folder, moment],
        stdout=subprocess.PIPE,
        text=True,
    )
    with process:
        try:
            assert process.stdout.readline() == "READY\n"
        finally:
            process.kill()

    finished = {path.name for path in store._folder.glob("*.parquet")}
    assert len(finished) == 1
    asked: list[str] = []
    chat = open_chat(
        [AIMessage("There are some orders.")],
        session_id=session_id,
        approve=lambda review: not asked.append(review.content),
    )
    assert chat.unfinished_question == "How many orders?"
    assert list(chat.resume())[-1] == Answer("There are some orders.")
    assert {path.name for path in store._folder.glob("*.parquet")} == finished
    assert asked == ([] if moment == "model" else ["result = 5"])
    results = [message for message in chat.history if isinstance(message, ToolMessage)]
    assert len(results) == (1 if moment == "model" else 2)


def test_idle_sessions_are_deleted(sessions: SessionStore, open_chat: Open) -> None:
    old, kept, active = (open_chat([DONE]) for _ in range(3))
    for chat in (old, kept, active):
        ask(chat, "question")
    with sessions._pool.connection() as connection:
        connection.execute(
            "UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', %s) "
            "WHERE thread_id = ANY(%s)",
            ('"2020-01-01T00:00:00+00:00"', [old.session_id, kept.session_id]),
        )
    assert sessions.delete_idle(30, keep=kept.session_id) == 1
    assert not sessions.exists(old.session_id)
    assert rows(sessions, "checkpoint_blobs", old.session_id) == 0
    assert sessions.exists(kept.session_id)
    assert sessions.exists(active.session_id)


def test_the_tools_cannot_read_conversations(sessions: SessionStore, reader: Engine) -> None:
    with reader.connect() as connection, pytest.raises(ProgrammingError, match="permission denied"):
        connection.execute(text(f"SELECT * FROM {SCHEMA}.checkpoints"))


def test_checkpoints_hold_no_images(sessions: SessionStore, open_chat: Open) -> None:
    def draw(messages: list[BaseMessage]) -> AIMessage:
        spec = {"chart_type": "bar", "x": "k", "y": "n", "title": "t"}
        result_id = json.loads(messages[-1].text)["data"]["result_id"]
        return calls(("chart_renderer", {"result_id": result_id, **spec}))

    chat = open_chat([sql("SELECT 'a' AS k, 1 AS n"), draw, DONE])
    ask(chat, "draw")
    with sessions._pool.connection() as connection:
        largest = connection.execute(
            "SELECT max(length(blob)) AS n FROM checkpoint_blobs WHERE thread_id = %s",
            (chat.session_id,),
        ).fetchone()["n"]
    assert largest < 10_000


def test_eight_turns_of_chained_refinements(open_chat: Open, reader: Engine) -> None:
    """Each turn edits the SQL that working memory shows, and restarts from the database."""
    base = (
        "SELECT r.name AS region, sum(i.quantity * i.unit_price * (1 - i.discount)) AS revenue "
        "FROM order_items i JOIN orders o USING (order_id) JOIN customers c USING (customer_id) "
        "JOIN regions r USING (region_id) JOIN products p USING (product_id) "
        "WHERE o.status = 'completed'"
    )
    filters = [
        " AND c.segment = 'enterprise'",
        " AND o.ordered_at >= '2026-01-01'",
        " AND p.unit_price > 50",
        " AND i.discount = 0",
        " AND i.quantity > 1",
        " AND r.name <> 'nowhere'",
        " AND o.ordered_at < '2026-10-01'",
    ]
    tail = " GROUP BY 1 ORDER BY 1"
    session_id = str(uuid4())
    last_result = ""
    seen_sql: list[str] = []
    for turn in range(8):

        def edit(messages: list[BaseMessage], turn: int = turn) -> AIMessage:
            if turn == 0:
                return sql(base + tail)
            memory = messages[0].text.split("# WORKING MEMORY")[1]
            earlier = next(line for line in memory.splitlines() if line.startswith("SELECT r.name"))
            seen_sql.append(earlier)
            return sql(earlier.replace(tail, filters[turn - 1] + tail))

        def answer(messages: list[BaseMessage]) -> AIMessage:
            return AIMessage(json.dumps(json.loads(messages[-1].text)["data"]))

        small = [intent("refinement", f"question {turn}", artifact_ids=[last_result])]
        chat = open_chat([edit, answer], small if turn else None, session_id=session_id)
        data = json.loads(ask(chat, f"refinement {turn}"))
        last_result = data["result_id"]
        with reader.connect() as connection:
            query = base + "".join(filters[:turn]) + tail
            expected = [float(row.revenue) for row in connection.execute(text(query))]
        assert expected
        assert [row["revenue"] for row in data["rows"]] == pytest.approx(expected)
    assert len(set(seen_sql)) == 7


@pytest.mark.live
@pytest.mark.usefixtures("sessions")  # Drops the schema afterwards.
def test_chained_refinements_on_the_real_model(
    tmp_path: Path, reader: Engine, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    """The Phase 3 acceptance check: 6 turns, a restart, and a budget that forces compression."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("CONTEXT_BUDGET_TOKENS", "11000")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(cli, "open_sessions", lambda settings: open_sessions(settings, SCHEMA))
    turns = [
        ("Total revenue by region in 2026", "TRUE", 5),
        ("Now filter to enterprise customers", "c.segment = 'enterprise'", 5),
        (
            "Only the third quarter",
            "o.ordered_at >= '2026-07-01' AND o.ordered_at < '2026-10-01'",
            5,
        ),
        ("Show that as a bar chart", "TRUE", 0),
        ("Same, but leave out order lines with a discount", "i.discount = 0", 5),
        ("And what is the total over all regions?", "TRUE", 1),
    ]
    where = "o.status = 'completed' AND o.ordered_at >= '2026-01-01'"
    try:
        for start, end, options in ((0, 3, []), (3, 6, ["--resume"])):
            lines = iter(
                [line for q, _, _ in turns[start:end] for line in (q, "/context", "/trace")]
            )
            monkeypatch.setattr("builtins.input", lambda prompt, lines=lines: next(lines, "/quit"))
            cli.get_settings.cache_clear()
            assert cli.main(["--as-of", "2026-12-31", *options]) == 0
    finally:
        cli.get_settings.cache_clear()
    output = capsys.readouterr().out
    answers = re.split(r"\[\d+ model calls", output.replace(",", ""))
    for number, (_, condition, count) in enumerate(turns):
        where += f" AND {condition}"
        group = "GROUP BY r.name" if count == 5 else ""
        with reader.connect() as connection:
            expected = connection.execute(
                text(
                    "SELECT sum(i.quantity * i.unit_price * (1 - i.discount)) FROM order_items i "
                    "JOIN orders o USING (order_id) JOIN customers c USING (customer_id) "
                    "JOIN regions r USING (region_id) JOIN products p USING (product_id) "
                    f"WHERE {where} {group}"
                )
            ).scalars()
            for value in list(expected)[:count]:
                assert re.search(rf"\b({int(value)}|{int(value) + 1})\b", answers[number]), number
    assert list(tmp_path.glob("*.png"))
    assert "(summarization)" in output
