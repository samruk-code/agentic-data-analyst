import json

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError
from sqlalchemy import create_engine

from app.config import Settings, get_settings
from app.db import create_readonly_engine
from tests.fakes import make_tools
from tools.store import ResultStore

NAMES = [
    "schema_inspector",
    "sql_query_runner",
    "file_reader",
    "python_executor",
    "chart_renderer",
]


@pytest.fixture
def tools(store: ResultStore) -> dict[str, BaseTool]:
    settings = Settings(_env_file=None)
    engine = create_engine(settings.readonly_database_url)  # Connects only when first used.
    return {tool.name: tool for tool in make_tools(store, engine, settings)}


def call(tool: BaseTool, **args: object) -> ToolMessage:
    return tool.invoke({"type": "tool_call", "id": "1", "name": tool.name, "args": args})


def test_all_five_tools_say_when_not_to_use_them(tools: dict[str, BaseTool]) -> None:
    assert list(tools) == NAMES
    for tool in tools.values():
        assert "Do NOT use when" in tool.description
        assert tool.args


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("sql_query_runner", {}),
        ("sql_query_runner", {"query": "SELECT 1", "row_limit": 0}),
        (
            "chart_renderer",
            {"result_id": "r", "chart_type": "pie", "x": "a", "y": "b", "title": "t"},
        ),
    ],
)
def test_arguments_are_validated(tools: dict[str, BaseTool], name: str, args: dict) -> None:
    with pytest.raises(ValidationError):
        call(tools[name], **args)


def test_failures_are_observations_not_exceptions(tools: dict[str, BaseTool]) -> None:
    message = call(tools["sql_query_runner"], query="DROP TABLE orders")
    assert json.loads(message.content)["error_type"] == "unsafe_sql"


@pytest.mark.integration
def test_question_to_chart_using_only_result_ids(store: ResultStore) -> None:
    settings = get_settings()
    engine = create_readonly_engine(settings)
    tools = {tool.name: tool for tool in make_tools(store, engine, settings)}
    try:
        schema = call(tools["schema_inspector"], question="revenue by category").content
        assert "## order_items" in schema
        rows = json.loads(
            call(
                tools["sql_query_runner"],
                query="""
                    SELECT p.category, extract(year FROM o.ordered_at) AS year,
                           sum(i.quantity * i.unit_price * (1 - i.discount)) AS revenue
                    FROM order_items i JOIN orders o USING (order_id)
                    JOIN products p USING (product_id)
                    WHERE o.status = 'completed' GROUP BY 1, 2
                """,
            ).content
        )["data"]["result_id"]
        code = f"result = datasets['{rows}'].groupby('category', as_index=False)['revenue'].sum()"
        totals = json.loads(call(tools["python_executor"], code=code, result_ids=[rows]).content)
        chart = call(
            tools["chart_renderer"],
            result_id=totals["data"]["result"]["result_id"],
            chart_type="bar",
            x="category",
            y="revenue",
            title="Revenue by category",
        )
        assert len(chart.artifact.figures) == 1
        assert chart.artifact.data["points_drawn"] == 5
        assert len(chart.content) < 1_000
    finally:
        engine.dispose()
