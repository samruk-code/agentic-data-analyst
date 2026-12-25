"""The five tools as LangChain tools.

Each returns (content, artifact): the model sees only the content (JSON, or Markdown for
schemas), and the artifact is
the full ToolResult, including any images.
"""

from collections.abc import Collection
from typing import Annotated

from langchain_core.tools import BaseTool, tool
from pydantic import Field
from sqlalchemy import Engine

from app.config import Settings
from tools.chart_renderer import ChartType, render_chart
from tools.envelope import ToolResult
from tools.file_reader import load_file, read_file
from tools.python_executor import execute_python
from tools.sandbox import Sandbox
from tools.schema_index import SchemaRetriever
from tools.schema_inspector import MAX_TABLES, TABLES_LIMIT, inspect_schema, render_schemas
from tools.sql_query_runner import DEFAULT_ROW_LIMIT, MAX_ROW_LIMIT, fetch_rows, run_sql_query
from tools.store import ResultStore

Output = tuple[str, ToolResult]

DATABASE, FILES = "database", "files"
ALL_SOURCES = frozenset({DATABASE, FILES})
_SOURCE_OF = {"schema_inspector": DATABASE, "sql_query_runner": DATABASE, "file_reader": FILES}


def render_result(tool: str, result: ToolResult) -> str:
    """What the model sees of a result."""
    return render_schemas(result) if tool == "schema_inspector" else result.for_model()


def _output(result: ToolResult) -> Output:
    return result.for_model(), result


def build_tools(
    store: ResultStore,
    engine: Engine,
    settings: Settings,
    retriever: SchemaRetriever,
    sandbox: Sandbox | None,
    sources: Collection[str] = ALL_SOURCES,
) -> list[BaseTool]:
    """Build the tools around one store. Tools can only see results from the same store.

    The tools of a source that is not in sources are left out.
    """
    # python_executor is left out, because its code may not give the same result twice.
    store.rebuild_with("sql_query_runner", lambda args: fetch_rows(engine=engine, **args)[0])
    store.rebuild_with(
        "file_reader", lambda args: load_file(upload_dir=settings.upload_dir, **args)
    )

    @tool(response_format="content_and_artifact")
    def schema_inspector(
        question: Annotated[
            str, Field(min_length=1, description="The question, or the data you are looking for")
        ],
        max_tables: Annotated[int, Field(ge=1, le=TABLES_LIMIT)] = MAX_TABLES,
    ) -> Output:
        """Find database tables relevant to a question.

        Returns columns, types, keys, descriptions, and 3 sample rows per table. Use this before
        writing SQL, so that you never guess a table or column name.

        Do NOT use when you already have the schema of the tables you need, or when the question
        is about an uploaded file (use file_reader).
        """
        result = inspect_schema(question, engine=engine, retriever=retriever, max_tables=max_tables)
        return render_result("schema_inspector", result), result

    @tool(response_format="content_and_artifact")
    def sql_query_runner(
        query: Annotated[str, Field(min_length=1, description="One PostgreSQL SELECT statement")],
        row_limit: Annotated[
            int, Field(ge=1, le=MAX_ROW_LIMIT, description="Most rows to keep")
        ] = DEFAULT_ROW_LIMIT,
    ) -> Output:
        """Run one read-only PostgreSQL SELECT.

        Returns a result_id for the stored rows, the columns, and the rows themselves if there are
        at most 30, or else a 3-row preview. Pass the result_id to python_executor or
        chart_renderer. Filter, join, and aggregate in SQL, so
        that results stay small. Pulling a large table without a filter is rejected.

        Columns marked "needs approval" hold personal data. The user is asked before a query that
        names one runs. Never use SELECT * on a table that has them.

        Do NOT use when you have not seen the schema yet (use schema_inspector), to change data
        (it will be rejected), or to query an uploaded file (use python_executor).
        """
        return _output(run_sql_query(query, engine=engine, store=store, row_limit=row_limit))

    @tool(response_format="content_and_artifact")
    def file_reader(
        filename: Annotated[str, Field(min_length=1, description="Name of the uploaded file")],
        sheet: Annotated[
            str | None, Field(description="Excel sheet name. Defaults to the first sheet")
        ] = None,
    ) -> Output:
        """Load an uploaded CSV, TSV, Parquet, JSON, JSONL, or XLSX file.

        Returns a result_id, the columns with types and null counts, and the first 50 rows.

        Do NOT use when the data is in the database (use sql_query_runner), or to load the same
        file again while its result_id still works.
        """
        return _output(
            read_file(filename, upload_dir=settings.upload_dir, store=store, sheet=sheet)
        )

    @tool(response_format="content_and_artifact")
    def python_executor(
        code: Annotated[
            str, Field(min_length=1, description="Python code. Assign the answer to `result`")
        ],
        result_ids: Annotated[
            list[str] | None, Field(description="Every result_id that the code reads")
        ] = None,
    ) -> Output:
        """Run Python on stored results, with pandas, numpy, scipy, and scikit-learn.

        Read inputs as DataFrames from datasets["<result_id>"], after listing the IDs in
        result_ids. Assign the answer to `result`: a DataFrame is stored and gets its own
        result_id. Nothing else is kept between calls. There is no network, no access to files, and
        no way to start other programs.

        Do NOT use when SQL can do it (filters, joins, sums, and averages belong in
        sql_query_runner), or to draw a bar, line, or scatter chart (use chart_renderer).
        """
        return _output(execute_python(code, store=store, sandbox=sandbox, result_ids=result_ids))

    @tool(response_format="content_and_artifact")
    def chart_renderer(
        result_id: Annotated[str, Field(description="The stored result to draw")],
        chart_type: Annotated[
            ChartType,
            Field(description="bar: compare categories. line: trend. scatter: two measures"),
        ],
        x: Annotated[str, Field(description="Column for the x axis or the categories")],
        y: Annotated[str, Field(description="Numeric column to plot")],
        title: Annotated[str, Field(min_length=1, description="What the chart shows")],
        group_by: Annotated[
            str | None, Field(description="Column that splits the data into up to 8 series")
        ] = None,
    ) -> Output:
        """Draw a bar, line, or scatter chart of a stored result and show it to the user.

        Bar and line charts need one row per x value (per group, with group_by), so aggregate
        first. Bars keep the row order of the result.

        Do NOT use when the answer is a single number or a few values (say them instead), or for
        other chart types (use matplotlib in python_executor).
        """
        return _output(
            render_chart(result_id, chart_type, x, y, title, store=store, group_by=group_by)
        )

    tools = [schema_inspector, sql_query_runner, file_reader, python_executor, chart_renderer]
    return [each for each in tools if _SOURCE_OF.get(each.name) in (None, *sources)]
