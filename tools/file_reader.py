"""Loads an uploaded CSV, Parquet, JSON, or Excel file into the result store."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from tools.envelope import ErrorType, ToolError, ToolResult
from tools.store import Recipe, ResultStore
from tools.validation import describe_columns, preview_rows, size_warnings

PREVIEW_ROWS = 50
MAX_FILE_BYTES = 50_000_000
SUFFIXES = (".csv", ".tsv", ".parquet", ".json", ".jsonl", ".xlsx")

_NULL_WORDS = {"na", "n/a", "nan", "null", "none", "-"}


def _resolve(filename: str, upload_dir: Path) -> Path:
    root = upload_dir.resolve()
    not_found = ToolError(
        ErrorType.NOT_FOUND,
        f"There is no uploaded file {filename!r}.",
        "Use the name of an uploaded file, exactly as the user gave it.",
    )
    try:
        # resolve() follows symlinks, so a link that leads out of the folder is refused too.
        path = (root / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise not_found
    except (OSError, ValueError) as error:
        raise not_found from error
    if path.suffix.lower() not in SUFFIXES:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            f"Files of type {path.suffix or '(none)'} are not supported.",
            f"Ask the user for one of: {', '.join(SUFFIXES)}.",
        )
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            f"The file is larger than {MAX_FILE_BYTES // 1_000_000} MB.",
            "Ask the user for a smaller file.",
        )
    return path


def _infer_type(column: pd.Series) -> pd.Series:
    """Convert text to numbers, booleans, or dates, but only if every value converts.

    Codes such as "00123" stay text, and "NA" is a null only in a column that is otherwise
    numeric or dates: elsewhere it can mean North America or Namibia.
    """
    stripped = column.str.strip()
    values = stripped.mask(stripped.str.lower().isin(_NULL_WORDS))
    present = values.dropna()
    if present.empty:
        return column
    if present.str.lower().isin({"true", "false"}).all():
        return values.str.lower().map({"true": True, "false": False}).astype("boolean")
    if present.str.fullmatch(r"[+-]?(0|[1-9]\d*)?(\.\d+)?([eE][+-]?\d+)?").all():
        try:
            return pd.to_numeric(values)
        except (ValueError, TypeError):
            return column
    if present.str.match(r"\d{4}-\d{2}-\d{2}").all():
        try:
            return pd.to_datetime(values, format="ISO8601")
        except (ValueError, TypeError):
            return column
    return column


def _read_delimited(path: Path, warnings: list[str]) -> pd.DataFrame:
    encoding = "utf-8-sig"
    try:
        content = path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        encoding = "latin-1"
        content = path.read_text(encoding=encoding)
        warnings.append("The file is not UTF-8. It was read as Latin-1, so check accented letters.")
    header = content.split("\n", 1)[0]
    separator = "\t" if path.suffix.lower() == ".tsv" else max(",;\t|", key=header.count)
    frame = pd.read_csv(
        path, sep=separator, encoding=encoding, dtype=str, keep_default_na=False, na_values=[""]
    )
    return frame.apply(_infer_type) if len(frame) else frame


def _read_json(path: Path) -> pd.DataFrame:
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        data = [json.loads(line) for line in content.splitlines() if line.strip()]
    else:
        data = json.loads(content)
    if isinstance(data, dict) and data and all(isinstance(value, list) for value in data.values()):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise ValueError("expected a list of objects")
    frame = pd.json_normalize(data)
    for name in frame.columns:
        if pd.api.types.infer_dtype(frame[name], skipna=True) == "string":
            frame[name] = _infer_type(frame[name].astype("str"))
    return frame


def _read_excel(path: Path, sheet: str | None, warnings: list[str]) -> pd.DataFrame:
    with pd.ExcelFile(path, engine="openpyxl") as book:
        if sheet is not None and sheet not in book.sheet_names:
            raise ToolError(
                ErrorType.NOT_FOUND,
                f"There is no sheet {sheet!r}.",
                f"Available sheets: {', '.join(map(str, book.sheet_names))}.",
            )
        name = sheet if sheet is not None else book.sheet_names[0]
        others = [str(other) for other in book.sheet_names if other != name]
        if sheet is None and others:
            warnings.append(f"Read sheet {name!r}. Other sheets: {', '.join(others)}.")
        return pd.read_excel(book, sheet_name=name, keep_default_na=False, na_values=[""])


def load_file(
    filename: str, *, upload_dir: Path, sheet: str | None = None, warnings: list[str] | None = None
) -> pd.DataFrame:
    warnings = [] if warnings is None else warnings
    path = _resolve(filename, upload_dir)
    try:
        match path.suffix.lower():
            case ".csv" | ".tsv":
                return _read_delimited(path, warnings)
            case ".json" | ".jsonl":
                return _read_json(path)
            case ".parquet":
                return pd.read_parquet(path)
            case _:
                return _read_excel(path, sheet, warnings)
    except ToolError:
        raise
    except Exception as error:  # Each parser raises its own types on a damaged file.
        raise ToolError(
            ErrorType.INVALID_INPUT,
            f"The file could not be read: {str(error)[:300]}",
            "Tell the user that the file looks damaged or is not in the expected format.",
        ) from error


def read_file(
    filename: str, *, upload_dir: Path, store: ResultStore, sheet: str | None = None
) -> ToolResult:
    echo: dict[str, Any] = {"filename": filename}
    if sheet is not None:
        echo["sheet"] = sheet
    warnings: list[str] = []
    try:
        frame = load_file(filename, upload_dir=upload_dir, sheet=sheet, warnings=warnings)
        result_id = store.put(frame, Recipe("file_reader", echo))
        frame = store.get(result_id)
    except ToolError as error:
        return ToolResult.fail(echo, error)
    return ToolResult.ok(
        echo,
        {
            "result_id": result_id,
            "row_count": len(frame),
            "columns": describe_columns(frame, nulls=True),
            "preview": preview_rows(frame, PREVIEW_ROWS),
        },
        warnings + size_warnings(frame),
    )
