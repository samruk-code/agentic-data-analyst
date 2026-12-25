"""Draws a bar, line, or scatter chart of a stored result."""

import io
from itertools import pairwise
from typing import Literal

import matplotlib as mpl
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from tools.envelope import ErrorType, ToolError, ToolResult
from tools.store import ResultStore
from tools.validation import truncate

ChartType = Literal["bar", "line", "scatter"]

MAX_BARS = 50
MAX_POINTS = 10_000

# A colorblind-checked order. Groups take colors in this order and never reuse one.
PALETTE = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)  # fmt: skip
# Scatter groups can touch in any combination, so each also gets its own shape.
MARKERS = "osD^vPX*"
SURFACE, INK, MUTED, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Otherwise a label with two dollar signs is typeset as a formula.
mpl.rcParams["text.parse_math"] = False


def _invalid(message: str, suggestion: str) -> ToolError:
    return ToolError(ErrorType.INVALID_INPUT, message, suggestion)


def _prepare(
    frame: pd.DataFrame,
    chart_type: str,
    x: str,
    y: str,
    group_by: str | None,
    warnings: list[str],
) -> pd.DataFrame:
    """Check the spec against the data and return only the rows and columns to draw."""
    if chart_type not in ("bar", "line", "scatter"):
        raise _invalid(f"Unknown chart type {chart_type!r}.", "Use bar, line, or scatter.")
    wanted = [x, y] if group_by is None else [x, y, group_by]
    if missing := [name for name in wanted if name not in frame.columns]:
        raise _invalid(
            f"Columns not in the result: {', '.join(missing)}.",
            f"Available columns: {', '.join(frame.columns[:50])}.",
        )
    if len(set(wanted)) < len(wanted):
        raise _invalid(
            "x, y, and group_by must be different columns.",
            "To compare several measures, query one row per x value and series: a column with the "
            "series name for group_by, and one numeric column for y.",
        )
    if not pd.api.types.is_numeric_dtype(frame[y]) or pd.api.types.is_bool_dtype(frame[y]):
        raise _invalid(f"The y column {y!r} is not numeric.", "Choose a numeric column for y.")
    if chart_type == "scatter" and not _is_continuous(frame[x]):
        raise _invalid(
            f"A scatter chart needs a numeric or date x, and {x!r} is neither.", "Use a bar chart."
        )

    frame = frame[wanted]
    finite = frame[y].abs() != float("inf")
    clean = frame[finite.fillna(False)].dropna()
    if dropped := len(frame) - len(clean):
        warnings.append(f"{dropped:,} rows with missing or infinite values are not drawn.")
    if clean.empty:
        raise _invalid("There are no rows to draw.", "Check the query that produced the result.")
    if group_by and clean[group_by].nunique() > len(PALETTE):
        raise _invalid(
            f"{group_by!r} has {clean[group_by].nunique()} groups; the most is {len(PALETTE)}.",
            "Keep the largest groups and combine the rest into 'Other'.",
        )
    if chart_type == "scatter":
        if len(clean) > MAX_POINTS:
            raise _invalid(
                f"{len(clean):,} points is too many; the most is {MAX_POINTS:,}.",
                "Aggregate or sample the data first.",
            )
        return clean
    keys = [x] if group_by is None else [x, group_by]
    if clean.duplicated(keys).any():
        raise _invalid(
            f"Several rows share the same {' and '.join(keys)}.",
            "Aggregate first so that each has one row, or set group_by.",
        )
    if chart_type == "bar" and clean[x].nunique() > MAX_BARS:
        raise _invalid(
            f"{x!r} has {clean[x].nunique()} values; a bar chart holds {MAX_BARS}.",
            "Keep the top values, or use a line chart for a time series.",
        )
    return clean


def _is_continuous(column: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(column) or (
        pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
    )


def _format_number(value: float, _position: object = None) -> str:
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e4, "K")):
        if abs(value) >= size:
            return f"{value / (1e3 if suffix == 'K' else size):,.3g}{suffix}"
    return f"{value:,.4g}"


def _labels(values: pd.Series) -> list[str]:
    if pd.api.types.is_datetime64_any_dtype(values):
        whole_days = (values == values.dt.normalize()).all()
        return list(values.dt.strftime("%Y-%m-%d" if whole_days else "%Y-%m-%d %H:%M"))
    return [truncate(str(value), 30) for value in values]


def _draw_bars(ax: Axes, table: pd.DataFrame) -> bool:
    """Draw grouped bars. Returns whether they are horizontal."""
    labels = _labels(table.index.to_series())
    horizontal = len(labels) > 12 or max(map(len, labels)) * len(labels) > 80
    count, groups = len(labels), len(table.columns)
    if horizontal:
        ax.figure.set_figheight(max(4.5, 1.5 + count * max(0.28, 0.16 * groups)))
    length = ax.figure.get_figheight() - 1.5 if horizontal else 7.0
    # Thin bars: at most 0.3 inches each, however few there are.
    width = min(0.8 / groups, 0.3 * count / length)
    for number, name in enumerate(table.columns):
        offsets = [i + (number - (groups - 1) / 2) * width for i in range(count)]
        style = {"color": PALETTE[number], "edgecolor": SURFACE, "linewidth": 1, "label": str(name)}
        draw = ax.barh if horizontal else ax.bar
        bars = draw(offsets, table[name], width, **style)
        if groups == 1 and count <= 12:
            ax.bar_label(bars, fmt=_format_number, padding=3, color=INK, fontsize=9)
    if horizontal:
        ax.set_yticks(range(count), labels)
        ax.invert_yaxis()
        ax.axvline(0, color=AXIS, linewidth=1)
    else:
        ax.set_xticks(range(count), labels)
        ax.set_xlim(-0.6, count - 0.4)
        ax.axhline(0, color=AXIS, linewidth=1)
    return horizontal


def _draw_lines(ax: Axes, table: pd.DataFrame) -> None:
    continuous = _is_continuous(table.index.to_series())
    if continuous:
        table = table.sort_index()
        positions = table.index
    else:
        positions = pd.RangeIndex(len(table))
        step = max(1, len(table) // 10)
        ax.set_xticks(range(0, len(table), step), _labels(table.index.to_series())[::step])
    ends = []
    for number, name in enumerate(table.columns):
        present = table[name].notna().to_numpy()
        xs, ys = positions[present], table[name][present]
        marker = "o" if len(xs) <= 40 else None
        color = PALETTE[number]
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=4, label=str(name))
        ends.append((xs[-1], ys.iloc[-1], str(name)))
    low, high = ax.get_ylim()
    heights = sorted(y for _, y, _ in ends)
    gaps = [b - a for a, b in pairwise(heights)]
    if 2 <= len(ends) <= 4 and min(gaps) > 0.06 * (high - low):
        for x, y, name in ends:
            ax.annotate(
                truncate(name, 20), (x, y), xytext=(7, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9,
            )  # fmt: skip


def _draw(
    frame: pd.DataFrame, chart_type: str, x: str, y: str, group_by: str | None, title: str
) -> bytes:
    figure = Figure(figsize=(8, 4.5), dpi=150, facecolor=SURFACE, layout="constrained")
    ax = figure.add_subplot(facecolor=SURFACE)
    horizontal = False
    if chart_type == "scatter":
        groups = [(y, frame)] if group_by is None else frame.groupby(group_by, sort=False)
        for number, (name, rows) in enumerate(groups):
            ax.scatter(
                rows[x], rows[y], s=36, color=PALETTE[number], marker=MARKERS[number],
                edgecolors=SURFACE, linewidths=0.8, label=str(name),
            )  # fmt: skip
    else:
        order = frame[x].drop_duplicates()
        if group_by is None:
            table = frame.set_index(x)[[y]]
        else:
            names = frame[group_by].drop_duplicates()
            table = frame.pivot(index=x, columns=group_by, values=y)
            table = table.reindex(index=order, columns=names)
        if chart_type == "bar":
            horizontal = _draw_bars(ax, table)
        else:
            _draw_lines(ax, table)

    value_axis = ax.xaxis if horizontal else ax.yaxis
    value_axis.set_major_formatter(FuncFormatter(_format_number))
    ax.grid(axis="both" if chart_type == "scatter" else value_axis.axis_name, color=GRID)
    ax.set_axisbelow(True)
    if chart_type != "bar" and pd.api.types.is_integer_dtype(frame[x]):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(truncate(y if horizontal else x, 60), color=MUTED)
    ax.set_ylabel(truncate(x if horizontal else y, 60), color=MUTED)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.set_title(truncate(title, 90), loc="left", color=INK, fontsize=13, pad=12)
    if group_by is not None:
        figure.legend(
            *ax.get_legend_handles_labels(), title=truncate(group_by, 40), frameon=False,
            loc="outside right upper", labelcolor=INK, fontsize=9, title_fontsize=9,
        )  # fmt: skip
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def render_chart(
    result_id: str,
    chart_type: ChartType,
    x: str,
    y: str,
    title: str,
    *,
    store: ResultStore,
    group_by: str | None = None,
) -> ToolResult:
    echo = {
        "result_id": result_id, "chart_type": chart_type, "x": x, "y": y,
        "group_by": group_by, "title": title,
    }  # fmt: skip
    warnings: list[str] = []
    try:
        frame = _prepare(store.get(result_id, warnings), chart_type, x, y, group_by, warnings)
    except ToolError as error:
        return ToolResult.fail(echo, error)
    figure = store.put_image(_draw(frame, chart_type, x, y, group_by, title))
    return ToolResult.ok(echo, {"points_drawn": len(frame)}, warnings, [figure])
