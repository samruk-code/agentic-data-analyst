"""Rejects SQL that is not a single plain SELECT, by inspecting the parsed statement.

This is the first layer and gives the clearer errors. The boundary that must hold is the
read-only database role: see infra/postgres/init/03_readonly_role.sql.
"""

import logging

import sqlglot
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError
from sqlglot import exp

from tools.envelope import ErrorType, ToolError

MAX_SQL_LENGTH = 20_000
LARGE_TABLE_ROWS = 1_000
SMALL_LIMIT = 100

_FORBIDDEN_NODES = (
    exp.DML,
    exp.DDL,
    exp.Alter,
    exp.Command,
    exp.Copy,
    exp.Drop,
    exp.Into,
    exp.Lock,
    exp.Merge,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.TruncateTable,
)

# Functions that read files, change settings, signal other sessions, run SQL held in a string,
# or exist only to waste time.
_FORBIDDEN_FUNCTION_PREFIXES = ("pg_", "lo_", "dblink", "has_", "txid_", "currval", "nextval")
_FORBIDDEN_FUNCTIONS = {
    "current_setting",
    "cursor_to_xml",
    "database_to_xml",
    "query_to_xml",
    "query_to_xml_and_xmlschema",
    "query_to_xmlschema",
    "schema_to_xml",
    "set_config",
    "setval",
    "table_to_xml",
}
_ALLOWED_FUNCTIONS = {"pg_typeof"}

# sqlglot logs a warning whenever it meets a statement it can only treat as a Command.
logging.getLogger("sqlglot").setLevel(logging.ERROR)


def _unsafe(reason: str) -> ToolError:
    return ToolError(
        ErrorType.UNSAFE_SQL,
        f"Query rejected: {reason}.",
        "Send one read-only SELECT statement. This tool cannot change data or settings.",
    )


def check_select_only(sql: str) -> None:
    """Raise ToolError unless sql is exactly one read-only SELECT."""
    if len(sql) > MAX_SQL_LENGTH:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            f"The query is longer than {MAX_SQL_LENGTH:,} characters.",
            "Write a shorter query.",
        )
    if "\x00" in sql:
        raise _unsafe("it contains a null character")
    try:
        parsed = sqlglot.parse(sql, read="postgres")
    except (sqlglot.errors.SqlglotError, RecursionError) as error:
        raise ToolError(
            ErrorType.SQL_ERROR,
            "The query could not be parsed as PostgreSQL.",
            "Check the syntax, then send one plain SELECT statement.",
        ) from error

    # A comment after the final semicolon parses as an empty Semicolon statement.
    statements = [node for node in parsed if node and not isinstance(node, exp.Semicolon)]
    if not statements:
        raise ToolError(ErrorType.INVALID_INPUT, "The query is empty.", "Send a SELECT statement.")
    if len(statements) > 1:
        raise _unsafe("it contains more than one statement")
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        raise _unsafe("only SELECT is allowed")

    for node in statement.walk():
        if isinstance(node, exp.Query):
            continue
        if isinstance(node, _FORBIDDEN_NODES):
            raise _unsafe(f"{node.key.upper()} is not allowed")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name not in _ALLOWED_FUNCTIONS and (
                name in _FORBIDDEN_FUNCTIONS or name.startswith(_FORBIDDEN_FUNCTION_PREFIXES)
            ):
                raise _unsafe(f"the function {name} is not allowed")
        if isinstance(node, exp.Table) and (
            node.db.lower() in {"pg_catalog", "information_schema"}
            or node.name.lower().startswith("pg_")
        ):
            raise ToolError(
                ErrorType.UNSAFE_SQL,
                "Query rejected: system catalogs are not available.",
                "Use schema_inspector to look up tables and columns.",
            )


def _limit(query: exp.Query) -> float:
    limit = query.args.get("limit")
    value = limit.expression if isinstance(limit, exp.Limit) else None
    return int(value.name) if isinstance(value, exp.Literal) and value.is_int else float("inf")


def unfiltered_tables(query: exp.Expression, ctes: dict[str, exp.Expression]) -> set[str]:
    """The tables whose rows a query returns as they are, or nothing if it reduces them."""
    ctes = {**ctes, **{cte.alias.lower(): cte.this for cte in getattr(query, "ctes", ())}}
    if isinstance(query, exp.Subquery | exp.Paren):
        return unfiltered_tables(query.this, ctes)
    if not isinstance(query, exp.Query) or _limit(query) <= SMALL_LIMIT:
        return set()
    if isinstance(query, exp.SetOperation):
        return unfiltered_tables(query.left, ctes) | unfiltered_tables(query.right, ctes)
    if any(query.args.get(part) for part in ("where", "group", "having", "distinct")):
        return set()
    if any(
        aggregate.find_ancestor(exp.Window, exp.Select) is query
        for item in query.expressions
        for aggregate in item.find_all(exp.AggFunc)
    ):
        return set()
    start = query.args.get("from_") or query.args.get("from")
    found: set[str] = set()
    for source in [start, *(query.args.get("joins") or ())]:
        table = source.this if source is not None else None
        if isinstance(table, exp.Table) and table.name.lower() not in ctes:
            found.add(table.name.lower())
        elif table is not None:
            name = table.name.lower() if isinstance(table, exp.Table) else None
            others = {key: value for key, value in ctes.items() if key != name}
            inner = unfiltered_tables(ctes[name] if name else table, others)
            if not inner:
                return set()  # A join with something already reduced.
            found |= inner
    return found


def check_full_pull(sql: str, row_limit: int, engine: Engine) -> None:
    """Refuse to copy out a large table row by row. Call check_select_only first.

    This is a hint that something is wrong, and easy to get around. The session's row limit is
    what bounds how much data can leave the database.
    """
    if row_limit <= SMALL_LIMIT:
        return
    names = unfiltered_tables(sqlglot.parse_one(sql, read="postgres"), {})
    if not names:
        return
    try:
        with engine.connect() as connection:
            large = connection.scalars(
                text(
                    "SELECT relname FROM pg_class WHERE relname = ANY(:names) "
                    "AND relnamespace = 'public'::regnamespace AND reltuples > :rows "
                    "ORDER BY relname"
                ),
                {"names": list(names), "rows": LARGE_TABLE_ROWS},
            ).all()
    except DBAPIError:
        return  # The query itself will report the problem.
    if large:
        raise ToolError(
            ErrorType.LIMIT_EXCEEDED,
            f"The query copies out every row of a large table ({', '.join(large)}).",
            f"Aggregate, add a WHERE filter, or use LIMIT {SMALL_LIMIT} or less.",
        )
