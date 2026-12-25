"""Runs one read-only SELECT and stores the rows."""

import pandas as pd
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from tools.envelope import ErrorType, ToolError, ToolResult
from tools.sensitivity import explain_denial
from tools.sql_guard import check_full_pull, check_select_only
from tools.store import Recipe, ResultStore
from tools.validation import describe_columns, size_warnings, visible_rows

DEFAULT_ROW_LIMIT = 1_000
MAX_ROW_LIMIT = 10_000
TIMEOUT_S = 30.0

# SQLSTATE code -> (error type, suggestion)
_SQL_ERRORS = {
    "57014": (
        ErrorType.TIMEOUT,
        "Filter to a shorter period, aggregate earlier, or join fewer tables.",
    ),
    "42703": (ErrorType.SQL_ERROR, "Check the column names with schema_inspector."),
    "42P01": (ErrorType.SQL_ERROR, "Check the table names with schema_inspector."),
    "42702": (ErrorType.SQL_ERROR, "Prefix the ambiguous column with its table alias."),
    "42803": (ErrorType.SQL_ERROR, "Add the column to GROUP BY or wrap it in an aggregate."),
    "42501": (ErrorType.PERMISSION_DENIED, "Use only the tables schema_inspector lists."),
    "25006": (ErrorType.PERMISSION_DENIED, "Data cannot be changed. Send a plain SELECT."),
}

# Connection failures, rejected logins, server shutdown, too many connections.
_CONNECTION_STATES = ("08", "28", "57P", "53300")


def translate_db_error(error: DBAPIError) -> ToolError:
    """Turn a driver error into one the model can act on."""
    state = getattr(error.orig, "sqlstate", None)
    if state is None and not isinstance(error, OperationalError | InterfaceError):
        return ToolError(ErrorType.SQL_ERROR, str(error.orig), "Fix the query and try again.")
    if state is None or state.startswith(_CONNECTION_STATES):
        return ToolError(
            ErrorType.CONNECTION_ERROR,
            "The database is not reachable.",
            "This is not a problem with the query. Tell the user the database is unavailable.",
        )
    diagnostics = error.orig.diag
    message = diagnostics.message_primary or "The query failed."
    if diagnostics.message_hint:
        message = f"{message} ({diagnostics.message_hint})"
    error_type, suggestion = _SQL_ERRORS.get(
        state, (ErrorType.SQL_ERROR, "Fix the query and try again.")
    )
    return ToolError(error_type, message, suggestion)


def _fetch(engine: Engine, sql: str, limit: int, timeout_s: float) -> pd.DataFrame:
    """Fetch at most limit rows through a server-side cursor, leaving the query itself as is."""
    with engine.connect() as connection:
        connection.execute(
            text("SELECT set_config('statement_timeout', :ms, true)"),
            {"ms": str(int(timeout_s * 1000))},
        )
        streaming = connection.execution_options(stream_results=True, yield_per=limit)
        # The driver reads % as a placeholder, even without parameters.
        with streaming.exec_driver_sql(sql.replace("%", "%%")) as result:
            return pd.DataFrame(result.fetchmany(limit), columns=list(result.keys()))


def fetch_rows(
    query: str, *, engine: Engine, row_limit: int, timeout_s: float = TIMEOUT_S
) -> tuple[pd.DataFrame, bool]:
    """Check and run a query. Returns at most row_limit rows, and whether there were more."""
    check_select_only(query)
    try:
        # One row more than asked for shows whether the result was cut.
        frame = _fetch(engine, query, row_limit + 1, timeout_s)
    except DBAPIError as error:
        raise explain_denial(query, translate_db_error(error)) from error
    return frame.iloc[:row_limit], len(frame) > row_limit


def run_sql_query(
    query: str,
    *,
    engine: Engine,
    store: ResultStore,
    row_limit: int = DEFAULT_ROW_LIMIT,
    timeout_s: float = TIMEOUT_S,
) -> ToolResult:
    echo = {"query": query, "row_limit": row_limit}
    warnings = []
    try:
        if row_limit < 1:
            raise ToolError(
                ErrorType.INVALID_INPUT, "row_limit must be at least 1.", "Use a positive number."
            )
        if row_limit > MAX_ROW_LIMIT:
            warnings.append(f"row_limit was lowered to the maximum of {MAX_ROW_LIMIT:,}.")
            row_limit = MAX_ROW_LIMIT
        check_select_only(query)
        check_full_pull(query, row_limit, engine)
        frame, truncated = fetch_rows(
            query, engine=engine, row_limit=row_limit, timeout_s=timeout_s
        )
        if truncated:
            warnings.append(
                f"Only the first {row_limit:,} rows were kept. Totals computed from this result "
                "would be wrong: aggregate in SQL instead."
            )
        result_id = store.put(
            frame, Recipe("sql_query_runner", {"query": query, "row_limit": row_limit})
        )
        frame = store.get(result_id)
    except ToolError as error:
        return ToolResult.fail(echo, error)
    return ToolResult.ok(
        echo,
        {
            "result_id": result_id,
            "row_count": len(frame),
            "truncated": truncated,
            "columns": describe_columns(frame),
            **visible_rows(frame),
        },
        warnings + size_warnings(frame),
    )
