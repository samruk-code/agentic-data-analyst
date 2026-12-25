"""Reads table definitions from Postgres, and writes them as text for the index and the model."""

import hashlib
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Connection, text

from tools.frames import normalize_frame
from tools.validation import MAX_COLUMNS, preview_rows, truncate

SAMPLE_ROWS = 3
MAX_CELL = 60
PATTERNS_FILE = Path(__file__).parents[1] / "infra" / "catalog" / "query_patterns.toml"

_COLUMNS_QUERY = text("""
    SELECT c.oid, c.relname AS table_name, obj_description(c.oid, 'pg_class') AS table_comment,
           a.attname AS name, format_type(a.atttypid, a.atttypmod) AS type,
           NOT a.attnotnull AS nullable, col_description(c.oid, a.attnum) AS comment,
           has_column_privilege(c.oid, a.attnum, 'SELECT') AS readable
    FROM pg_class AS c
    JOIN pg_attribute AS a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
    WHERE c.relnamespace = to_regnamespace(:schema)
      AND c.relkind IN ('r', 'p', 'v', 'm')
      AND has_any_column_privilege(c.oid, 'SELECT')
    ORDER BY c.relname, a.attnum
""")
_KEYS_QUERY = text("""
    SELECT conrelid AS oid, pg_get_constraintdef(oid) AS definition
    FROM pg_constraint
    WHERE contype IN ('p', 'f') AND connamespace = to_regnamespace(:schema)
    ORDER BY contype DESC, conname
""")

Table = dict[str, Any]


def load_tables(connection: Connection, schema: str = "public") -> dict[str, Table]:
    """The tables that this connection may read, by name."""
    tables: dict[int, Table] = {}
    for row in connection.execute(_COLUMNS_QUERY, {"schema": schema}):
        table = tables.setdefault(
            row.oid,
            {"table": row.table_name, "description": row.table_comment, "columns": [], "keys": []},
        )
        column = {"name": row.name, "type": row.type, "nullable": row.nullable}
        if row.comment:
            column["description"] = row.comment
        if not row.readable:
            column["needs_approval"] = True
        table["columns"].append(column)
    for row in connection.execute(_KEYS_QUERY, {"schema": schema}):
        if row.oid in tables:
            tables[row.oid]["keys"].append(row.definition)
    return {table["table"]: table for table in tables.values()}


def sample_rows(
    connection: Connection, table: Table, schema: str = "public"
) -> list[dict[str, Any]]:
    """A few rows, without the columns that need approval."""
    quote = connection.dialect.identifier_preparer.quote_identifier
    names = ", ".join(
        quote(column["name"]).replace("%", "%%")
        for column in table["columns"]
        if "needs_approval" not in column
    )
    result = connection.exec_driver_sql(
        f"SELECT {names} FROM {quote(schema)}.{quote(table['table'])} LIMIT {SAMPLE_ROWS}"
    )
    frame = pd.DataFrame(result.fetchall(), columns=list(result.keys()))
    return preview_rows(normalize_frame(frame), SAMPLE_ROWS)


def load_patterns(path: Path = PATTERNS_FILE) -> dict[str, list[str]]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def describe(table: Table, patterns: Sequence[str] = ()) -> str:
    """The searchable definition of a table, without its sample rows."""
    lines = [f"Table {table['table']}: {table['description'] or 'no description'}"]
    if patterns:
        lines.append(f"Used for: {'; '.join(patterns)}")
    lines.append("Columns:")
    for column in table["columns"]:
        comment = f": {column['description']}" if "description" in column else ""
        if "needs_approval" in column:
            comment += " (needs approval)"
        lines.append(f"- {column['name']} ({column['type']}){comment}")
    return "\n".join([*lines, *table["keys"]])


def fingerprint(definition: str, model: str) -> str:
    """Changes when a table has to be embedded again. Sample rows do not count."""
    return hashlib.sha256(f"{model}\n{definition}".encode()).hexdigest()


def document(definition: str, samples: Sequence[Mapping[str, Any]]) -> str:
    """The text to index. The samples come last, because the models cut off long texts."""
    rows = [", ".join(f"{k}={_cell(v)}" for k, v in row.items()) for row in samples]
    return "\n".join([definition, "Sample rows:", *rows]) if rows else definition


def _cell(value: Any) -> str:
    """One table cell. Data must not be able to end the cell or the row."""
    if value is None:
        return ""
    return (
        truncate(" ".join(str(value).split()), MAX_CELL).replace("\\", "\\\\").replace("|", "\\|")
    )


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return [
        f"| {' | '.join(_cell(value) for value in row)} |"
        for row in (header, ["---"] * len(header), *rows)
    ]


def _description_cell(value: str) -> str:
    # Comments hold business rules, so they are not cut like sample values.
    return " ".join(value.split()).replace("|", "\\|")


def render_markdown(table: Table) -> str:
    lines = [f"## {table['table']}", ""]
    if table["description"]:
        lines += [_description_cell(table["description"]), ""]
    lines += ["| column | type | nullable | description |", "| --- | --- | --- | --- |"]
    for column in table["columns"][:MAX_COLUMNS]:
        nullable = "yes" if column["nullable"] else "no"
        comment = _description_cell(column.get("description", ""))
        if "needs_approval" in column:
            comment = f"Personal data, needs approval. {comment}".strip()
        lines.append(f"| {_cell(column['name'])} | {column['type']} | {nullable} | {comment} |")
    if (hidden := len(table["columns"]) - MAX_COLUMNS) > 0:
        lines.append(f"\n{hidden} more columns are not shown.")
    if table["keys"]:
        lines += ["", "Keys: " + "; ".join(table["keys"])]
    if samples := table.get("sample_rows"):
        header = list(samples[0])
        lines += ["", "Sample rows:", ""]
        lines += _markdown_table(header, [[row.get(name) for name in header] for row in samples])
    return "\n".join(lines)
