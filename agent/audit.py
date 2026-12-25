"""The audit log: an append-only record of what each session did, in Postgres.

It is also the ledger for the session limits. Counts kept in the conversation state would be
rolled back together with a failed turn.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langgraph.config import get_config
from sqlalchemy import JSON, bindparam, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from tools.privacy import scrub, scrub_data
from tools.validation import truncate

SCHEMA = "audit"
MAX_OUTPUT = 2_000
WITHHELD = "[withheld: this session has personal data]"
PERSONAL_DATA = "personal_data"


def current_session() -> str:
    """The session ID, inside a running agent."""
    return get_config().get("configurable", {}).get("thread_id", "")


class AuditUnavailable(Exception):
    """The log could not be written, so nothing may run."""


@dataclass(frozen=True)
class Event:
    session_id: str
    event: str
    tool: str | None = None
    call_id: str | None = None
    inputs: dict[str, Any] | None = None
    output: str | None = None
    error_type: str | None = None
    latency_ms: int | None = None
    row_count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class Usage:
    tool_calls: int = 0
    rows: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class AuditLog:
    """What to log, and how to clean it. Subclasses say where it is stored."""

    def __init__(self) -> None:
        self._personal: set[str] = set()

    def record(self, session_id: str, event: str, **details: Any) -> None:
        """Raises AuditUnavailable if it cannot be stored."""
        if details.get("inputs") is not None:
            details["inputs"] = scrub_data(details["inputs"])
        if (output := details.get("output")) is not None:
            hidden = self.has_personal_data(session_id)
            details["output"] = WITHHELD if hidden else truncate(scrub(output), MAX_OUTPUT)
        self._append(Event(session_id, event, **details))
        if event == PERSONAL_DATA:
            self._personal.add(session_id)

    def has_personal_data(self, session_id: str) -> bool:
        """Whether the user approved a query on personal data in this session."""
        return session_id in self._personal

    @property
    def any_personal_data(self) -> bool:
        """The same for any session that this process has worked on."""
        return bool(self._personal)

    def open_session(self, session_id: str) -> None:
        """Learn about a session that an earlier process worked on."""
        if any(event["event"] == PERSONAL_DATA for event in self.events(session_id)):
            self._personal.add(session_id)

    def usage(self, session_id: str) -> Usage:
        raise NotImplementedError

    def events(self, session_id: str) -> Sequence[dict[str, Any]]:
        raise NotImplementedError

    def _append(self, event: Event) -> None:
        raise NotImplementedError


class MemoryAuditLog(AuditLog):
    """Kept in memory, for tests and evaluation runs."""

    def __init__(self) -> None:
        super().__init__()
        self.stored: list[Event] = []

    def _append(self, event: Event) -> None:
        self.stored.append(event)

    def events(self, session_id: str) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.stored if event.session_id == session_id]

    def usage(self, session_id: str) -> Usage:
        events = [event for event in self.stored if event.session_id == session_id]
        return Usage(
            len({event.call_id for event in events if event.event == "tool_start"}),
            sum(event.row_count or 0 for event in events if event.event == "tool_end"),
            sum(event.input_tokens or 0 for event in events),
            sum(event.output_tokens or 0 for event in events),
        )


class PostgresAuditLog(AuditLog):
    """Writes with a role that can only insert. Reads as the owner."""

    def __init__(self, settings: Settings, schema: str = SCHEMA) -> None:
        super().__init__()
        options = {"connect_args": {"connect_timeout": 5}, "pool_pre_ping": True}
        self._writer = create_engine(settings.audit_database_url, **options)
        self._reader = create_engine(settings.database_url, **options)
        self._table = f'"{schema}".events'

    def _append(self, event: Event) -> None:
        values = asdict(event)
        names = ", ".join(values)
        marks = ", ".join(f":{name}" for name in values)
        statement = text(f"INSERT INTO {self._table} ({names}) VALUES ({marks})").bindparams(
            bindparam("inputs", type_=JSON(none_as_null=True))
        )
        # Postgres text cannot hold null characters.
        for name in ("output", "tool"):
            values[name] = values[name] and values[name].replace("\x00", "\\x00")
        values["inputs"] = _without_nulls(values["inputs"])
        try:
            with self._writer.begin() as connection:
                connection.execute(statement, values)
        except SQLAlchemyError as error:
            raise AuditUnavailable(
                "The audit log cannot be written. If the database is older than Phase 5, "
                'see "Safety setup" in README.md.'
            ) from error

    def usage(self, session_id: str) -> Usage:
        # A tool call that waited for approval starts twice, but has one ID.
        query = text(f"""
            SELECT count(DISTINCT call_id) FILTER (WHERE event = 'tool_start') AS tool_calls,
                   coalesce(sum(row_count) FILTER (WHERE event = 'tool_end'), 0) AS rows,
                   coalesce(sum(input_tokens), 0) AS input_tokens,
                   coalesce(sum(output_tokens), 0) AS output_tokens
            FROM {self._table} WHERE session_id = :session_id
        """)
        row = self._read(query, session_id)[0]
        return Usage(**{name: int(value) for name, value in row.items()})

    def events(self, session_id: str) -> Sequence[dict[str, Any]]:
        query = f"SELECT * FROM {self._table} WHERE session_id = :session_id ORDER BY event_id"
        return self._read(text(query), session_id)

    def _read(self, query: Any, session_id: str) -> list[dict[str, Any]]:
        try:
            with self._reader.connect() as connection:
                rows = connection.execute(query, {"session_id": session_id}).mappings()
                return [dict(row) for row in rows]
        except SQLAlchemyError as error:
            raise AuditUnavailable("The audit log cannot be read.") from error

    def close(self) -> None:
        self._writer.dispose()
        self._reader.dispose()


def _without_nulls(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "\\x00")
    if isinstance(value, dict):
        return {_without_nulls(key): _without_nulls(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


class ModelCallRecorder(BaseCallbackHandler):
    """Logs the tokens of every model call, including the small model's."""

    raise_error = True  # Without the log there would be no limit.

    def __init__(self, audit: AuditLog, session_id: str) -> None:
        self._audit = audit
        self._session_id = session_id

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        self._audit.record(
            self._session_id,
            "model_call",
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )
