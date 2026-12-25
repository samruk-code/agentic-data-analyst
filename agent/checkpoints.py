"""Conversation checkpoints in Postgres, in a schema that the agent's tools cannot read."""

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings
from tools.envelope import ErrorType, ToolResult

SCHEMA = "agent_state"
WEB_PREFIX = "web-"  # Sessions of the web app. The command line does not offer to resume them.


def create_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=[ToolResult, ErrorType])


class SessionStore:
    """Saved conversations. A session's ID is its LangGraph thread_id."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self.saver = PostgresSaver(pool, serde=create_serializer())
        self.saver.setup()

    def exists(self, session_id: str) -> bool:
        with self._pool.connection() as connection:
            query = "SELECT 1 FROM checkpoints WHERE thread_id = %s LIMIT 1"
            return connection.execute(query, (session_id,)).fetchone() is not None

    def latest(self) -> str | None:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT thread_id FROM checkpoints WHERE NOT starts_with(thread_id, %s) "
                "ORDER BY (checkpoint->>'ts')::timestamptz DESC LIMIT 1",
                (WEB_PREFIX,),
            ).fetchone()
        return row["thread_id"] if row else None

    def delete_idle(self, days: float, keep: str | None = None) -> int:
        """Delete sessions without activity for this long, except keep. Returns how many."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id "
                "HAVING max((checkpoint->>'ts')::timestamptz) < now() - %s * interval '1 day'",
                (days,),
            ).fetchall()
        idle = [row["thread_id"] for row in rows if row["thread_id"] != keep]
        self.saver.prune(idle, strategy="delete")
        return len(idle)


@contextmanager
def open_sessions(settings: Settings, schema: str = SCHEMA) -> Iterator[SessionStore]:
    """Connect as the owner. Raises psycopg_pool.PoolTimeout if the database is unreachable."""
    conninfo = make_conninfo(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        connect_timeout=5,
        options=f"-c search_path={schema}",
    )
    options = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    pool = ConnectionPool(conninfo, kwargs=options, min_size=1, max_size=4, open=False)
    try:
        pool.open(wait=True, timeout=6)
        with pool.connection() as connection:
            # Not in the init scripts: those run only when the database volume is empty.
            connection.execute(
                sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))
            )
        yield SessionStore(pool)
    finally:
        pool.close()
