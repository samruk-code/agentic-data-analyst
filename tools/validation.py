"""Keeps tool output small enough for an LLM context."""

import json
from typing import Any

import pandas as pd

MAX_COLUMNS = 50
MAX_TEXT = 200
PREVIEW_ROWS = 3
MAX_FULL_ROWS = 30
MAX_FULL_CHARS = 6_000


def truncate(text: str, limit: int) -> str:
    return (
        text if len(text) <= limit else f"{text[:limit]}… [{len(text) - limit:,} more characters]"
    )


def describe_columns(frame: pd.DataFrame, *, nulls: bool = False) -> list[dict[str, Any]]:
    columns = []
    for name in frame.columns[:MAX_COLUMNS]:
        column: dict[str, Any] = {"name": truncate(name, MAX_TEXT), "type": str(frame[name].dtype)}
        if nulls:
            column["nulls"] = int(frame[name].isna().sum())
        columns.append(column)
    return columns


def preview_rows(frame: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    """The first rows as JSON-safe records, with long cells and extra columns cut."""
    head = frame.iloc[:limit, :MAX_COLUMNS]
    records = json.loads(head.to_json(orient="records", date_format="iso", default_handler=str))
    return [
        {
            truncate(name, MAX_TEXT): truncate(value, MAX_TEXT) if isinstance(value, str) else value
            for name, value in record.items()
        }
        for record in records
    ]


def visible_rows(frame: pd.DataFrame) -> dict[str, Any]:
    """All rows of a short result, so that the model can quote them, or else a marked preview.

    Models invent the rows they cannot see unless the output says that some are missing.
    """
    if len(frame) <= MAX_FULL_ROWS:
        rows = preview_rows(frame, MAX_FULL_ROWS)
        if len(frame) <= PREVIEW_ROWS or len(json.dumps(rows)) <= MAX_FULL_CHARS:
            return {"rows": rows}
    return {
        "preview": preview_rows(frame, PREVIEW_ROWS),
        "preview_note": f"Only {PREVIEW_ROWS} of {len(frame):,} rows are shown. You have not seen "
        "the others: query for them before quoting them.",
    }


def size_warnings(frame: pd.DataFrame) -> list[str]:
    warnings = []
    if frame.empty:
        warnings.append("The result has no rows. Check the filters before drawing conclusions.")
    if len(frame.columns) > MAX_COLUMNS:
        warnings.append(
            f"Only the first {MAX_COLUMNS} of {len(frame.columns)} columns are listed. "
            "The stored result has all of them."
        )
    return warnings
