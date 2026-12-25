"""Explains why the database refused a query on personal data. The database does the refusing."""

import tomllib
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp

from tools.envelope import ErrorType, ToolError

SENSITIVITY_FILE = Path(__file__).parents[1] / "infra" / "catalog" / "sensitivity.toml"


@lru_cache
def sensitive_columns() -> dict[str, list[str]]:
    return tomllib.loads(SENSITIVITY_FILE.read_text(encoding="utf-8"))


def explain_denial(query: str, error: ToolError) -> ToolError:
    """Tell a query that names personal columns, which the user can approve, from other denials."""
    if error.error_type != ErrorType.PERMISSION_DENIED:
        return error
    tree = sqlglot.parse_one(query, read="postgres")
    tables = {table.name.lower() for table in tree.find_all(exp.Table)}
    used = {column.name.lower() for column in tree.find_all(exp.Column)}
    hidden = {
        f"{table}.{column}": column in used
        for table, columns in sensitive_columns().items()
        if table in tables
        for column in columns
    }
    if named := [name for name, is_used in hidden.items() if is_used]:
        return ToolError(
            ErrorType.NEEDS_APPROVAL,
            f"The query reads personal data ({', '.join(named)}), which needs the user's approval.",
            "Answer without these columns, for example with IDs.",
        )
    if hidden:
        return ToolError(
            ErrorType.PERMISSION_DENIED,
            f"The query reads whole rows, which include personal data ({', '.join(hidden)}).",
            "List the columns you need instead of using *.",
        )
    return error
