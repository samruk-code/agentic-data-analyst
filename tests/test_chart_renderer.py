import pandas as pd
import pytest

from tools.chart_renderer import render_chart
from tools.envelope import ErrorType, ToolResult
from tools.store import ResultStore

SALES = pd.DataFrame(
    {
        "month": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-02-01", "2026-02-01"]),
        "region": ["EU", "US", "EU", "US"],
        "revenue": [10.0, 20.0, 15.0, -5.0],
        "cost": [1, 2, 3, 4],
    }
)


def draw(store: ResultStore, frame: pd.DataFrame, chart_type: str, **spec: str) -> ToolResult:
    spec = {"x": "month", "y": "revenue", "title": "Revenue"} | spec
    return render_chart(store.put(frame), chart_type, store=store, **spec)


@pytest.mark.parametrize(
    ("chart_type", "spec"),
    [
        ("bar", {"group_by": "region"}),
        ("line", {"group_by": "region"}),
        ("scatter", {"x": "cost", "group_by": "region"}),
        ("scatter", {"x": "cost"}),
        ("line", {"x": "cost", "title": "From $5 to $10"}),
        ("bar", {"x": "cost"}),
    ],
)
def test_valid_specs_give_a_png(store: ResultStore, chart_type: str, spec: dict) -> None:
    result = draw(store, SALES, chart_type, **spec)
    assert result.success, result.error_message
    assert result.data["points_drawn"] == 4
    assert store.get_image(result.figures[0]).startswith(b"\x89PNG")


@pytest.mark.parametrize(
    ("chart_type", "spec", "message"),
    [
        ("pie", {}, "Unknown chart type"),
        ("bar", {"y": "profit"}, "Columns not in the result: profit"),
        ("bar", {"y": "region"}, "not numeric"),
        ("bar", {"x": "revenue"}, "must be different"),
        ("bar", {}, "Several rows share"),
        ("line", {}, "Several rows share"),
        ("scatter", {"x": "region"}, "numeric or date"),
    ],
)
def test_bad_specs_are_explained(
    store: ResultStore, chart_type: str, spec: dict, message: str
) -> None:
    result = draw(store, SALES, chart_type, **spec)
    assert result.error_type == ErrorType.INVALID_INPUT
    assert message in result.error_message
    assert result.suggestion


def test_size_limits(store: ResultStore) -> None:
    many = pd.DataFrame({"x": range(60), "y": range(60), "g": range(60)})
    assert "bar chart holds" in draw(store, many, "bar", x="x", y="y").error_message
    assert "groups" in draw(store, many, "line", x="x", y="y", group_by="g").error_message


def test_missing_values_are_reported_and_empty_data_fails(store: ResultStore) -> None:
    frame = pd.DataFrame({"x": ["a", "b", "c"], "y": [1.0, None, float("inf")]})
    result = draw(store, frame, "bar", x="x", y="y")
    assert result.data["points_drawn"] == 1
    assert "2 rows" in result.warnings[0]
    assert "no rows" in draw(store, frame.iloc[1:2], "bar", x="x", y="y").error_message


def test_unknown_result_id(store: ResultStore) -> None:
    result = render_chart("res_unknown", "bar", "x", "y", "t", store=store)
    assert result.error_type == ErrorType.NOT_FOUND
