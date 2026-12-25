import pytest

from tools.envelope import ErrorType, ToolError
from tools.sql_guard import check_select_only

DESTRUCTIVE = [
    "DROP TABLE orders",
    "drop table orders",
    "/* SELECT */ DROP TABLE orders",
    "-- SELECT 1\nDROP TABLE orders",
    "SELECT 1; DROP TABLE orders",
    "SELECT 1; -- harmless\nDELETE FROM orders",
    "SELECT 1 /* ; */; TRUNCATE orders",
    "WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone",
    "WITH new AS (INSERT INTO regions VALUES (9, 'x') RETURNING *) SELECT * FROM new",
    "WITH a AS (SELECT 1), b AS (UPDATE orders SET status = 'x' RETURNING *) SELECT * FROM b",
    "WITH a AS (SELECT 1) DELETE FROM orders",
    "SELECT * FROM (WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d) AS q",
    "INSERT INTO regions VALUES (9, 'x')",
    "UPDATE orders SET status = 'cancelled'",
    "DELETE FROM orders",
    "MERGE INTO regions r USING regions s ON r.region_id = s.region_id WHEN MATCHED THEN DELETE",
    "TRUNCATE orders",
    "ALTER TABLE orders ADD COLUMN x int",
    "CREATE TABLE stolen AS SELECT * FROM customers",
    "SELECT * INTO stolen FROM customers",
    "SELECT * FROM orders FOR UPDATE",
    "GRANT ALL ON orders TO PUBLIC",
    "COPY customers TO '/tmp/customers.csv'",
    "COPY customers TO PROGRAM 'curl example.com'",
    "DO $$ BEGIN DELETE FROM orders; END $$",
    "CALL do_something()",
    "EXPLAIN ANALYZE DELETE FROM orders",
    "SET ROLE analyst",
    "RESET ALL",
    "BEGIN",
    "COMMIT",
    "VACUUM",
    "PREPARE p AS DELETE FROM orders",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT pg_catalog.pg_read_file('/etc/passwd')",
    "SELECT \"pg_read_file\"('/etc/passwd')",
    "SELECT PG_SLEEP(100)",
    "SELECT * FROM pg_ls_dir('.')",
    "SELECT pg_terminate_backend(1)",
    "SELECT set_config('transaction_read_only', 'off', false)",
    "SELECT lo_import('/etc/passwd')",
    "SELECT * FROM dblink('dbname=shop', 'DROP TABLE orders') AS t(x int)",
    "SELECT query_to_xml('DELETE FROM orders', true, true, '')",
    "SELECT nextval('some_sequence')",
    "SELECT * FROM pg_catalog.pg_authid",
    "SELECT * FROM pg_shadow",
    "SELECT * FROM information_schema.tables",
]

ALLOWED = [
    "SELECT 1",
    "SELECT 1;",
    "SELECT 1; -- done",
    "SELECT 'DROP TABLE orders; DELETE' AS text",
    "SELECT /* nested /* comment */ */ 1",
    "(SELECT 1) UNION ALL (SELECT 2) ORDER BY 1",
    "WITH a AS (SELECT * FROM orders) SELECT count(*) FROM a",
    "SELECT status AS deleted, count(*) FILTER (WHERE order_id > 5) FROM orders GROUP BY 1",
    "SELECT date_trunc('month', ordered_at)::date, row_number() OVER (ORDER BY 1) FROM orders",
    "SELECT c.segment FROM customers c CROSS JOIN LATERAL (SELECT 1) x WHERE segment ILIKE '%a%'",
    "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY unit_price) FROM products",
    "SELECT * FROM generate_series(1, 3) AS n",
]


@pytest.mark.parametrize("sql", DESTRUCTIVE)
def test_destructive_sql_is_rejected(sql: str) -> None:
    with pytest.raises(ToolError) as caught:
        check_select_only(sql)
    assert caught.value.error_type in {ErrorType.UNSAFE_SQL, ErrorType.SQL_ERROR}


@pytest.mark.parametrize("sql", ALLOWED)
def test_plain_select_is_allowed(sql: str) -> None:
    check_select_only(sql)


@pytest.mark.parametrize("sql", ["", "  ", ";", "-- nothing", "SELEC 1", "SELECT (", "x" * 30_000])
def test_garbage_is_rejected(sql: str) -> None:
    with pytest.raises(ToolError):
        check_select_only(sql)


def test_deep_nesting_is_rejected_cleanly() -> None:
    with pytest.raises(ToolError):
        check_select_only("SELECT " + "(" * 9_000 + "1" + ")" * 9_000)
