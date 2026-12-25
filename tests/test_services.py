"""Checks against the running docker compose services: uv run pytest -m integration"""

from collections.abc import Iterator

import pytest
import redis
from sqlalchemy import Connection, Engine, create_engine, text

from app.config import get_settings
from tools.schema_catalog import load_patterns, load_tables

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def db() -> Iterator[Connection]:
    engine = create_engine(get_settings().database_url, connect_args={"connect_timeout": 5})
    with engine.connect() as connection:
        yield connection
    engine.dispose()


@pytest.mark.parametrize(
    ("table", "minimum"),
    [
        ("regions", 5),
        ("customers", 2_000),
        ("products", 100),
        ("orders", 10_000),
        ("order_items", 20_000),
    ],
)
def test_table_is_seeded(db: Connection, table: str, minimum: int) -> None:
    assert db.scalar(text(f"SELECT count(*) FROM {table}")) >= minimum


def test_every_table_is_seeded_commented_and_readable(db: Connection, reader: Engine) -> None:
    with reader.connect() as connection:
        tables = load_tables(connection)
    names = set(db.scalars(text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")))
    assert set(tables) == names == set(load_patterns())
    assert len(names) == 32
    for name, table in tables.items():
        assert table["description"], name
        assert db.scalar(text(f"SELECT EXISTS (SELECT FROM {name})")), name


def test_the_ledger_agrees_with_the_orders(db: Connection) -> None:
    query = """
        SELECT (SELECT sum(amt) FROM gl_txn WHERE acct_no = 4000)
             - (SELECT sum(quantity * unit_price * (1 - discount))
                FROM order_items JOIN orders USING (order_id) WHERE status = 'completed')
    """
    assert abs(db.scalar(text(query))) < 1


def test_every_quarter_has_orders(db: Connection) -> None:
    query = "SELECT count(DISTINCT date_trunc('quarter', ordered_at)) FROM orders"
    assert db.scalar(text(query)) == 12


def test_every_order_has_items(db: Connection) -> None:
    query = (
        "SELECT count(*) FROM orders LEFT JOIN order_items USING (order_id) WHERE line_no IS NULL"
    )
    assert db.scalar(text(query)) == 0


def test_no_order_predates_signup(db: Connection) -> None:
    query = (
        "SELECT count(*) FROM orders JOIN customers USING (customer_id) "
        "WHERE ordered_at < created_at"
    )
    assert db.scalar(text(query)) == 0


def test_pgvector_is_installed(db: Connection) -> None:
    assert db.scalar(text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")) == 1


def test_redis_responds() -> None:
    assert redis.Redis.from_url(get_settings().redis_url, socket_connect_timeout=5).ping()
