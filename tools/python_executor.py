"""Runs analysis code in the sandbox: see tools/sandbox.py."""

import base64
import binascii
import io
import json
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tools.envelope import ErrorType, ToolError, ToolResult
from tools.sandbox import Sandbox, parse_reply
from tools.store import Recipe, ResultStore
from tools.validation import describe_columns, size_warnings, truncate, visible_rows

TIMEOUT_S = 30.0
MAX_OUTPUT_CHARS = 4_000
MAX_FIGURES = 5
MAX_ROWS = 1_000_000
MAX_COLUMNS = 1_000

_FIX_CODE = "Fix the code and try again."
_OUT_OF_MEMORY = 137


def _invalid_reply() -> ToolError:
    return ToolError(ErrorType.EXECUTION_ERROR, "The code returned an invalid result.", _FIX_CODE)


def _read_table(data: bytes) -> pd.DataFrame:
    """Load a table that the code made. Few bytes can stand for very many rows."""
    try:
        file = pq.ParquetFile(io.BytesIO(data))
        if file.metadata.num_rows > MAX_ROWS or file.metadata.num_columns > MAX_COLUMNS:
            raise ToolError(
                ErrorType.EXECUTION_ERROR,
                f"The result has more than {MAX_ROWS:,} rows or {MAX_COLUMNS:,} columns.",
                "Aggregate or filter it first.",
            )
        return file.read().to_pandas()
    except (pa.ArrowException, OSError, ValueError, TypeError) as error:
        raise _invalid_reply() from error


def _read_figures(figures: Any) -> list[bytes]:
    if not isinstance(figures, list) or len(figures) > MAX_FIGURES:
        raise _invalid_reply()
    try:
        images = [base64.b64decode(figure, validate=True) for figure in figures]
    except (binascii.Error, TypeError, ValueError) as error:
        raise _invalid_reply() from error
    if not all(image.startswith(b"\x89PNG\r\n\x1a\n") for image in images):
        raise _invalid_reply()
    return images


def execute_python(
    code: str,
    *,
    store: ResultStore,
    sandbox: Sandbox | None,
    result_ids: list[str] | None = None,
    timeout_s: float = TIMEOUT_S,
) -> ToolResult:
    result_ids = result_ids or []
    echo = {"code": code, "result_ids": result_ids}
    data: dict[str, Any] = {}
    warnings: list[str] = []
    try:
        try:
            compile(code, "code.py", "exec")
        except (SyntaxError, ValueError) as error:
            raise ToolError(ErrorType.INVALID_INPUT, f"Syntax error: {error}", _FIX_CODE) from error
        if sandbox is None:
            raise ToolError(
                ErrorType.EXECUTION_ERROR,
                "Python is switched off, because its sandbox needs Docker.",
                "Use SQL instead, or tell the user what cannot be answered without Python.",
            )
        inputs = {key: store.get(key, warnings).to_parquet() for key in result_ids}
        reply, exit_code = sandbox.run(code, inputs, timeout_s)
        parsed = parse_reply(reply)
        if parsed is None:
            reason = "It used too much memory." if exit_code == _OUT_OF_MEMORY else ""
            raise ToolError(
                ErrorType.EXECUTION_ERROR,
                f"Python stopped unexpectedly (exit code {exit_code}). {reason}".strip(),
                "The code may have used too much memory or ended the process. Simplify it.",
            )
        output, table = parsed
        data["stdout"] = truncate(str(output.get("stdout", "")), MAX_OUTPUT_CHARS)
        if "error" in output:
            message = str(output["error"])[-MAX_OUTPUT_CHARS:]
            suggestion = _FIX_CODE
            if "KeyError: 'res_" in message:
                suggestion = "List every result_id the code uses in result_ids."
            raise ToolError(ErrorType.EXECUTION_ERROR, message, suggestion)
        images = _read_figures(output.get("figures", []))
        result = output.get("result")
        if result is not None and not isinstance(result, dict):
            raise _invalid_reply()
        if result and result.get("kind") == "table":
            result_id = store.put(_read_table(table), Recipe("python_executor", echo))
            frame = store.get(result_id)
            data["result"] = {
                "result_id": result_id,
                "row_count": len(frame),
                "columns": describe_columns(frame),
                **visible_rows(frame),
            }
            warnings += size_warnings(frame)
        elif result:
            value = result.get("value")
            as_json = json.dumps(value, ensure_ascii=False)
            fits = len(as_json) <= MAX_OUTPUT_CHARS
            data["result"] = value if fits else truncate(as_json, MAX_OUTPUT_CHARS)
        figures = [store.put_image(image) for image in images]
        if not result and not figures and not data["stdout"].strip():
            warnings.append("The code produced no output. Assign the answer to result or print it.")
    except ToolError as error:
        return ToolResult.fail(echo, error, data or None)
    return ToolResult.ok(echo, data, warnings, figures)
