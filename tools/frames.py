"""DataFrame clean-up. Depends on pandas only, because the python_executor child loads it too."""

import json

import pandas as pd


def _unique_names(columns: pd.Index) -> list[str]:
    names: list[str] = []
    # Grouped aggregations give tuples such as ("revenue", "sum").
    labels = [
        "_".join(str(part) for part in column if part != "")
        if isinstance(column, tuple)
        else str(column)
        for column in columns
    ]
    taken = set(labels)
    for label in labels:
        name = label
        if name in names:
            number = 2
            while f"{name}_{number}" in taken:
                number += 1
            name = f"{name}_{number}"
            taken.add(name)
        names.append(name)
    return names


def _as_text(value: object) -> object:
    if isinstance(value, dict | list):
        return json.dumps(value, default=str, ensure_ascii=False)
    return value if pd.api.types.is_scalar(value) and pd.isna(value) else str(value)


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Give a frame unique string column names and column types that Parquet can hold."""
    frame = frame.copy(deep=False)
    if not isinstance(frame.index, pd.RangeIndex):
        # A meaningful index, such as groupby keys, becomes ordinary columns.
        named = any(name is not None for name in frame.index.names)
        frame.index = frame.index.set_names(
            [None if name in frame.columns else name for name in frame.index.names]
        )
        frame = frame.reset_index(drop=not named and frame.index.dtype.kind in "iu")
    else:
        frame = frame.reset_index(drop=True)
    frame.columns = _unique_names(frame.columns)
    for name in frame.columns:
        column = frame[name]
        if column.dtype != object:
            continue
        kind = pd.api.types.infer_dtype(column, skipna=True)
        if kind in {"decimal", "integer", "floating", "mixed-integer-float"}:
            frame[name] = pd.to_numeric(column.map(float, na_action="ignore"))
        elif kind == "boolean":
            frame[name] = column.astype("boolean")
        elif kind == "date":
            frame[name] = pd.to_datetime(column, errors="coerce")
        elif kind not in {"string", "empty"}:
            frame[name] = column.map(_as_text)
    return frame
