"""schema_inspector and sql_query_runner against the seeded database."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DBAPIError

from app.config import get_settings
from tests.fakes import FakeRetriever
from tests.test_sql_guard import ALLOWED
from tools.envelope import ErrorType
from tools.schema_index import Found
from tools.schema_inspector import inspect_schema, render_schemas
from tools.schema_models import ModelUnavailable
from tools.sql_query_runner import run_sql_query
from tools.store import ResultStore

pytestmark = pytest.mark.integration

SLOW_QUERY = "SELECT count(*) FROM order_items a CROSS JOIN order_items b CROSS JOIN order_items c"


# The guard is bypassed here: the database role has to hold on its own.
@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM orders",
        "INSERT INTO regions VALUES (99, 'x')",
        "UPDATE orders SET status = 'cancelled'",
        "TRUNCATE orders",
        "DROP TABLE order_items",
        "CREATE TABLE public.stolen (x int)",
        "CREATE TEMP TABLE scratch (x int)",
        "SELECT pg_read_file('/etc/passwd')",
        "COPY customers TO PROGRAM 'true'",
        "SELECT rolpassword FROM pg_authid",
    ],
)
def test_role_refuses_writes_even_in_a_read_write_transaction(statement: str) -> None:
    engine = create_engine(get_settings().readonly_database_url)
    try:
        with engine.connect() as connection:
            connection.execute(text("SET TRANSACTION READ WRITE"))
            with pytest.raises(DBAPIError) as caught:
                connection.execute(text(statement))
            assert caught.value.orig.sqlstate == "42501"  # insufficient_privilege
    finally:
        engine.dispose()


def test_engine_transactions_are_read_only(reader: Engine) -> None:
    with reader.connect() as connection:
        assert connection.scalar(text("SHOW transaction_read_only")) == "on"


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed_sql_runs(reader: Engine, store: ResultStore, sql: str) -> None:
    result = run_sql_query(sql, engine=reader, store=store, row_limit=100)
    assert result.success, result.error_message


def test_result_shape(reader: Engine, store: ResultStore) -> None:
    query = "SELECT name, unit_price FROM products ORDER BY product_id"
    result = run_sql_query(query, engine=reader, store=store)
    assert result.data["row_count"] == 100
    assert result.data["truncated"] is False
    assert [column["name"] for column in result.data["columns"]] == ["name", "unit_price"]
    assert len(result.data["preview"]) == 3
    assert store.get(result.data["result_id"])["unit_price"].dtype == "float64"


def test_percent_signs_reach_the_database_unchanged(reader: Engine, store: ResultStore) -> None:
    query = "SELECT '100%' AS a, '%s %(x)s %%' AS b, 7 % 4 AS c, 'abc' LIKE '%b%' AS d"
    result = run_sql_query(query, engine=reader, store=store)
    assert result.data["rows"] == [{"a": "100%", "b": "%s %(x)s %%", "c": 3, "d": True}]


def test_rows_beyond_the_cap_are_cut_and_reported(reader: Engine, store: ResultStore) -> None:
    query = "SELECT order_id FROM orders ORDER BY order_id"
    result = run_sql_query(query, engine=reader, store=store, row_limit=5)
    assert result.data["row_count"] == 5
    assert result.data["truncated"] is True
    assert "first 5 rows" in result.warnings[0]
    exact = run_sql_query("SELECT * FROM regions", engine=reader, store=store, row_limit=5)
    assert exact.data["truncated"] is False


def test_hard_cap(reader: Engine, store: ResultStore) -> None:
    result = run_sql_query(
        "SELECT order_id FROM order_items WHERE quantity > 0",
        engine=reader,
        store=store,
        row_limit=1_000_000,
    )
    assert result.data["row_count"] == 10_000


def test_empty_result_is_a_success_with_a_warning(reader: Engine, store: ResultStore) -> None:
    result = run_sql_query("SELECT * FROM orders WHERE false", engine=reader, store=store)
    assert result.success
    assert result.data["row_count"] == 0
    assert len(result.data["columns"]) == 4
    assert "no rows" in result.warnings[0]


@pytest.mark.parametrize(
    ("query", "error_type", "hint"),
    [
        ("SELECT nope FROM regions", ErrorType.SQL_ERROR, "schema_inspector"),
        ("SELECT * FROM nope", ErrorType.SQL_ERROR, "schema_inspector"),
        ("SELECT status, count(*) FROM orders", ErrorType.SQL_ERROR, "GROUP BY"),
        ("SELECT 1 / 0", ErrorType.SQL_ERROR, "Fix the query"),
        ("DROP TABLE orders", ErrorType.UNSAFE_SQL, "read-only"),
    ],
)
def test_errors_tell_the_model_what_to_do(
    reader: Engine, store: ResultStore, query: str, error_type: ErrorType, hint: str
) -> None:
    result = run_sql_query(query, engine=reader, store=store)
    assert not result.success
    assert result.error_type == error_type
    assert hint in result.suggestion
    assert result.input["query"] == query


def test_slow_query_times_out(reader: Engine, store: ResultStore) -> None:
    result = run_sql_query(SLOW_QUERY, engine=reader, store=store, timeout_s=0.3)
    assert result.error_type == ErrorType.TIMEOUT
    assert run_sql_query("SELECT 1", engine=reader, store=store).success


def test_unreachable_database_is_not_blamed_on_the_query(store: ResultStore) -> None:
    engine = create_engine("postgresql+psycopg://x:y@127.0.0.1:1/none")
    result = run_sql_query("SELECT 1", engine=engine, store=store)
    assert result.error_type == ErrorType.CONNECTION_ERROR
    schema = inspect_schema("orders", engine=engine, retriever=FakeRetriever())
    assert schema.error_type == ErrorType.CONNECTION_ERROR


def test_schema_has_types_keys_and_samples(reader: Engine) -> None:
    result = inspect_schema("prices", engine=reader, retriever=FakeRetriever("products"))
    table = result.data["tables"][0]
    assert table["table"] == "products"
    types = {column["name"]: column["type"] for column in table["columns"]}
    assert types["unit_price"] == "numeric(10,2)"
    assert "PRIMARY KEY (product_id)" in table["keys"]
    assert len(table["sample_rows"]) == 3


def test_only_the_top_matches_reach_the_model(reader: Engine) -> None:
    result = inspect_schema("sales", engine=reader, retriever=FakeRetriever(), max_tables=2)
    content = render_schemas(result)
    assert [line for line in content.splitlines() if line.startswith("## ")] == [
        "## orders",
        "## order_items",
    ]
    assert "2 best matches of 32 tables" in content
    assert "employees" not in content
    assert "Net revenue = quantity * unit_price" in content


def test_a_table_that_is_gone_is_left_out_with_a_warning(reader: Engine) -> None:
    retriever = FakeRetriever("orders", "renamed_since")
    result = inspect_schema("sales", engine=reader, retriever=retriever)
    assert [table["table"] for table in result.data["tables"]] == ["orders"]
    assert "renamed or removed" in render_schemas(result)


def test_an_old_index_is_reported(reader: Engine) -> None:
    def warnings(hours: int) -> list[str]:
        retriever = FakeRetriever(indexed_at=datetime.now(UTC) - timedelta(hours=hours))
        return inspect_schema("sales", engine=reader, retriever=retriever).warnings

    assert warnings(23) == []
    assert "more than 24 hours ago" in warnings(25)[0]


def test_failures_stay_json_for_the_loop_guard(reader: Engine) -> None:
    result = inspect_schema("x", engine=reader, retriever=FakeRetriever(), max_tables=99)
    assert json.loads(render_schemas(result))["error_type"] == "invalid_input"


def test_a_missing_model_is_explained(reader: Engine) -> None:
    class Offline:
        def search(self, question: str, k: int) -> Found:
            raise ModelUnavailable("some-model")

    result = inspect_schema("x", engine=reader, retriever=Offline())
    assert "some-model" in result.error_message
